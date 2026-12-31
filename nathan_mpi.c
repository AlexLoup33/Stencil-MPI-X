#include "mpi.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define DEFAULT_STENCIL_SIZE 100
/* largest side such that size * size still fits in an int */

typedef float stencil_t;

/** conduction coeff used in computation */
static const stencil_t alpha = 0.02;

/** threshold for convergence */
static const stencil_t epsilon = 0.0001;

/* local blocks, including a ghost layer of halo.width cells on each side */
static stencil_t *restrict values = NULL;
static stencil_t *restrict prev_values = NULL;

static int size_x = DEFAULT_STENCIL_SIZE;
static int size_y = DEFAULT_STENCIL_SIZE;

#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

/* UP is towards increasing y, DOWN towards decreasing y */
typedef enum { LEFT, RIGHT, UP, DOWN, _DIRECTION_COUNT } Direction;
enum { X, Y };

typedef struct {
  int start_pos[2];
  int end_pos[2];
  int len[2];
} AreaRange;

static struct {
  MPI_Comm comm;
  int my_rank;
  int my_grid_pos[2];
  AreaRange my_range;
  int grid_size[2];
  int neighbor[_DIRECTION_COUNT];
  int stride; /* width of a local row, ghosts included */
} cart;

static struct {
  int my_rank;
  int nb_procs;
} world;

/* halo exchange description, constant once set by halo_init. All arrays are
   indexed by the direction in which the data travels */
static struct {
  int width;
  int send_at[_DIRECTION_COUNT];
  int recv_at[_DIRECTION_COUNT];
  MPI_Datatype type[_DIRECTION_COUNT]; // Column or Row from the next line
  MPI_Datatype Column, Row;
} halo = {};

/** index in the local arrays; (0,0) is the first owned cell */
static inline int idx(int x, int y) {
  return (x + halo.width) + cart.stride * (y + halo.width);
}

/** initial value of a cell, given its global coordinates */
static stencil_t initial_value(int x, int y) {
  if (x == 0)
    return y;
  if (x == size_x - 1)
    return size_y - y - 1;
  if (y == 0)
    return x;
  if (y == size_y - 1)
    return size_x - x - 1;
  return 0;
}

/** init stencil values to 0, borders to non-zero */
static void stencil_init(void) {
  const int k = halo.width;
  const size_t n = (size_t)cart.stride * (cart.my_range.len[Y] + 2 * k);
  values = calloc(n, sizeof(stencil_t));
  prev_values = calloc(n, sizeof(stencil_t));
  if (!values || !prev_values) {
    perror("calloc");
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  /* ghosts too, so that both buffers hold the fixed global borders there */
  for (int y = -k; y < cart.my_range.len[Y] + k; y++) {
    for (int x = -k; x < cart.my_range.len[X] + k; x++) {
      const int gx = cart.my_range.start_pos[X] + x;
      const int gy = cart.my_range.start_pos[Y] + y;
      if (gx < 0 || gx >= size_x || gy < 0 || gy >= size_y)
        continue;
      values[idx(x, y)] = prev_values[idx(x, y)] = initial_value(gx, gy);
    }
  }
}

static void stencil_free(void) {
  free(values);
  free(prev_values);
}

/** precompute what to send and receive; needs cart and halo.width */
static void halo_init(void) {
  const int k = halo.width;
  const int w = cart.my_range.len[X];
  const int h = cart.my_range.len[Y];

  /* k columns of the owned rows */
  MPI_Type_vector(h, k, cart.stride, MPI_FLOAT, &halo.Column);
  MPI_Type_commit(&halo.Column);
  /* k whole rows, ghost columns included: this carries the corners */
  MPI_Type_contiguous(k * cart.stride, MPI_FLOAT, &halo.Row);
  MPI_Type_commit(&halo.Row);

  halo.send_at[LEFT] = idx(0, 0);
  halo.send_at[RIGHT] = idx(w - k, 0);
  halo.send_at[UP] = idx(-k, h - k);
  halo.send_at[DOWN] = idx(-k, 0);

  /* data is received in the ghost cells on the opposite side */
  halo.recv_at[LEFT] = idx(w, 0);
  halo.recv_at[RIGHT] = idx(-k, 0);
  halo.recv_at[UP] = idx(-k, -k);
  halo.recv_at[DOWN] = idx(-k, h);

  halo.type[LEFT] = halo.type[RIGHT] = halo.Column;
  halo.type[UP] = halo.type[DOWN] = halo.Row;
}

/** fill the ghost cells of prev_values with the neighbors' border cells */
static void exchange_halos(void) {
  /* left/right first, then up/down, which forwards the corners */
  for (int first = LEFT; first < _DIRECTION_COUNT; first += 2) {
    MPI_Request req[2];
    for (int i = 0; i < 2; i++) {
      const int dir = first + i;
      const int opposite = dir ^ 1; /* LEFT <-> RIGHT, UP <-> DOWN */
      MPI_Isendrecv(&prev_values[halo.send_at[dir]], 1, halo.type[dir],
                    cart.neighbor[dir], dir, &prev_values[halo.recv_at[dir]], 1,
                    halo.type[dir], cart.neighbor[opposite], dir, cart.comm,
                    &req[i]);
    }
    MPI_Waitall(2, req, MPI_STATUSES_IGNORE);
  }
}

/** compute the next stencil step, return 1 if this process has converged */
static int stencil_step(int step) {
  /* switch buffers */
  stencil_t *tmp = prev_values;
  prev_values = values;
  values = tmp;

  const int phase = step % halo.width;
  if (phase == 0)
    exchange_halos();

  /* ghost layers to recompute: one less at each step after an exchange */
  const int depth = halo.width - 1 - phase;
  const int w = cart.my_range.len[X];
  const int h = cart.my_range.len[Y];

  /* extend towards neighbors, but skip the fixed global borders */
  const int first_x = cart.neighbor[LEFT] == MPI_PROC_NULL ? 1 : -depth;
  const int first_y = cart.neighbor[DOWN] == MPI_PROC_NULL ? 1 : -depth;
  const int last_x =
      cart.neighbor[RIGHT] == MPI_PROC_NULL ? w - 2 : w - 1 + depth;
  const int last_y = cart.neighbor[UP] == MPI_PROC_NULL ? h - 2 : h - 1 + depth;

  int convergence = 1;
  for (int y = first_y; y <= last_y; y++) {
    for (int x = first_x; x <= last_x; x++) {
      values[idx(x, y)] =
          alpha * (prev_values[idx(x - 1, y)] + prev_values[idx(x + 1, y)] +
                   prev_values[idx(x, y - 1)] + prev_values[idx(x, y + 1)]) +
          (1.0 - 4.0 * alpha) * prev_values[idx(x, y)];
      convergence &=
          (fabs(prev_values[idx(x, y)] - values[idx(x, y)]) <= epsilon);
    }
  }

  return convergence;
}

/** run until all processes converge at the same step, and return that step.
    values is left at that step */
static int stencil_run(void) {
  const int k = halo.width;
  const size_t bytes =
      (size_t)cart.stride * (cart.my_range.len[Y] + 2 * k) * sizeof(stencil_t);
  int *local = malloc(k * sizeof(int));  /* my flag for each of the k steps */
  int *global = malloc(k * sizeof(int)); /* same, combined over processes */
  stencil_t *snapshot = malloc(bytes);   /* grid before the k steps */
  if (!local || !global || !snapshot) {
    perror("malloc");
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  int result = -1; /* not converged yet */
  for (int start = 0; result < 0; start += k) {
    if (k > 1)
      memcpy(snapshot, values, bytes);

    for (int i = 0; i < k; i++)
      local[i] = stencil_step(start + i);
    MPI_Allreduce(local, global, k, MPI_INT, MPI_LAND, cart.comm);

    for (int i = 0; i < k; i++) {
      if (!global[i])
        continue;
      result = start + i;
      if (i < k - 1) {
        /* we went too far: go back and redo the steps up to this one */
        memcpy(values, snapshot, bytes);
        for (int j = 0; j <= i; j++)
          stencil_step(start + j);
      }
      break;
    }
  }

  free(local);
  free(global);
  free(snapshot);
  return result;
}

static void block_range(int size, int nb_blocks, int block_id, int *range_start,
                        int *range_end, int *range_len) {
  int base = size / nb_blocks;
  int rem = size % nb_blocks;
  *range_start = block_id * base + MIN(block_id, rem);
  *range_end = *range_start + base + (block_id < rem ? 1 : 0);
  *range_len = *range_end - *range_start;
}

static AreaRange compute_range(const int nb_blocks[2], const int block_pos[2]) {
  AreaRange result;
  block_range(size_x, nb_blocks[X], block_pos[X], &result.start_pos[X],
              &result.end_pos[X], &result.len[X]);
  block_range(size_y, nb_blocks[Y], block_pos[Y], &result.start_pos[Y],
              &result.end_pos[Y], &result.len[Y]);
  return result;
}

/** collect all blocks on rank 0; returns the full grid there, NULL elsewhere */
static stencil_t *gather_all(void) {
  /* send my block without its ghost layer */
  int sizes[2] = {cart.my_range.len[Y] + 2 * halo.width, cart.stride};
  int subsizes[2] = {cart.my_range.len[Y], cart.my_range.len[X]};
  int starts[2] = {halo.width, halo.width};
  MPI_Datatype block;
  MPI_Type_create_subarray(2, sizes, subsizes, starts, MPI_ORDER_C, MPI_FLOAT,
                           &block);
  MPI_Type_commit(&block);

  MPI_Request req;
  MPI_Isend(values, 1, block, 0, 0, cart.comm, &req);

  stencil_t *global = NULL;
  if (cart.my_rank == 0) {
    global = malloc((size_t)size_x * size_y * sizeof(stencil_t));
    if (!global) {
      perror("malloc");
      MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    for (int r = 0; r < world.nb_procs; r++) {
      int pos[2];
      MPI_Cart_coords(cart.comm, r, 2, pos);
      const AreaRange a = compute_range(cart.grid_size, pos);

      int gsizes[2] = {size_y, size_x};
      int gsub[2] = {a.len[Y], a.len[X]};
      int gstarts[2] = {a.start_pos[Y], a.start_pos[X]};
      MPI_Datatype dest;
      MPI_Type_create_subarray(2, gsizes, gsub, gstarts, MPI_ORDER_C, MPI_FLOAT,
                               &dest);
      MPI_Type_commit(&dest);
      MPI_Recv(global, 1, dest, r, 0, cart.comm, MPI_STATUS_IGNORE);
      MPI_Type_free(&dest);
    }
  }

  MPI_Wait(&req, MPI_STATUS_IGNORE);
  MPI_Type_free(&block);
  return global;
}

static void stencil_save(const stencil_t *grid) {
  const char *filename = "pmg/stencil000.pmg";
  mkdir("pmg", 0755); /* fails harmlessly if it already exists */

  fprintf(stderr, "# saving to file %s...\n", filename);
  FILE *fp = fopen(filename, "wb");
  if (!fp) {
    perror("Failed to open file");
    return;
  }
  fprintf(fp, "P5\n%d %d\n255\n", size_x, size_y);
  const stencil_t dynamic_range = MAX(size_x, size_y);
  for (int y = 0; y < size_y; y++) {
    for (int x = 0; x < size_x; x++) {
      uint8_t gray = (uint8_t)(255.0 * (grid[x + size_x * y] / dynamic_range));
      fwrite(&gray, sizeof(uint8_t), 1, fp);
    }
  }
  fclose(fp);
}

static void print_mpi_info(void) {
  for (int i = 0; i < world.nb_procs; i++) {
    MPI_Barrier(MPI_COMM_WORLD);
    if (i == world.my_rank) {
      printf("-------------------------\n"
             "world: #%d/%d, cart: #%d/%d\n"
             "grid pos: %d;%d\n"
             "grid size: %d;%d\n"
             "proc area: %dx%d\n"
             "proc range X: [%d;%d[\n"
             "proc range Y: [%d;%d[\n"
             "neighbors ranks: %d,%d,%d,%d (left,right,up,down)\n"
             "-------------------------\n",
             world.my_rank, world.nb_procs, cart.my_rank, world.nb_procs,
             cart.my_grid_pos[X], cart.my_grid_pos[Y], cart.grid_size[X],
             cart.grid_size[Y], cart.my_range.len[X], cart.my_range.len[Y],
             cart.my_range.start_pos[X], cart.my_range.end_pos[X],
             cart.my_range.start_pos[Y], cart.my_range.end_pos[Y],
             cart.neighbor[LEFT], cart.neighbor[RIGHT], cart.neighbor[UP],
             cart.neighbor[DOWN]);
      fflush(stdout);
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);
}

/** parse an integer in [min; max], or print the usage and exit */
static int parse_int(const char *arg, int min, const char *program) {
  char *end;
  const long n = strtol(arg, &end, 10);
  if (end == arg || *end != '\0' || n < min) {
    if (world.my_rank == 0)
      fprintf(stderr,
              "usage: %s [size [halo]]   (3 <= size , default %d; "
              "halo >= 1, default 1)\n",
              program, DEFAULT_STENCIL_SIZE);
    MPI_Finalize();
    exit(EXIT_FAILURE);
  }
  return (int)n;
}

/** read the grid size and halo width from argv, if given */
static void parse_args(int argc, char **argv) {
  if (argc > 1) {
    size_x = size_y = parse_int(argv[1], 3, argv[0]);
  } else {
  	size_x = size_y = DEFAULT_STENCIL_SIZE;
  }
  if (argc > 2) {
    halo.width = parse_int(argv[2], 1, argv[0]);
  } else {
    halo.width = 1;
  }
}

static void mpi_init(int *argc, char ***argv) {
  /* FUNNELED: with threads, only the main thread makes MPI calls */
  int provided;
  MPI_Init_thread(argc, argv, MPI_THREAD_FUNNELED, &provided);
  if (provided < MPI_THREAD_FUNNELED) {
    fprintf(stderr, "MPI does not support MPI_THREAD_FUNNELED\n");
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  MPI_Comm_rank(MPI_COMM_WORLD, &world.my_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world.nb_procs);

  parse_args(*argc, *argv);

  // cart comm & grid init
  MPI_Dims_create(world.nb_procs, 2, cart.grid_size);
  if (cart.grid_size[X] > size_x || cart.grid_size[Y] > size_y) {
    if (world.my_rank == 0)
      fprintf(stderr, "too many processes for a %dx%d grid\n", size_x, size_y);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  int periods[2] = {0, 0};
  MPI_Cart_create(MPI_COMM_WORLD, 2, cart.grid_size, periods, 1, &cart.comm);
  MPI_Comm_rank(cart.comm, &cart.my_rank);
  MPI_Cart_coords(cart.comm, cart.my_rank, 2, cart.my_grid_pos);

  // neighbors init (MPI_PROC_NULL on the domain borders)
  MPI_Cart_shift(cart.comm, X, 1, &cart.neighbor[LEFT], &cart.neighbor[RIGHT]);
  MPI_Cart_shift(cart.comm, Y, 1, &cart.neighbor[DOWN], &cart.neighbor[UP]);

  // block areas
  cart.my_range = compute_range(cart.grid_size, cart.my_grid_pos);
  /* a halo only comes from the direct neighbor, so it must fit in any block */
  const int min_len =
      MIN(size_x / cart.grid_size[X], size_y / cart.grid_size[Y]);
  const long long side_x = cart.my_range.len[X] + 2LL * halo.width;
  const long long side_y = cart.my_range.len[Y] + 2LL * halo.width;
  if (halo.width > min_len || side_x * side_y > INT_MAX) {
    if (world.my_rank == 0)
      fprintf(stderr, "halo %d is too large (smallest block side: %d)\n",
              halo.width, min_len);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  cart.stride = (int)side_x;

  halo_init();
}

static void mpi_deinit(void) {
  MPI_Type_free(&halo.Column);
  MPI_Type_free(&halo.Row);
  MPI_Comm_free(&cart.comm);
  MPI_Finalize();
}

int main(int argc, char *argv[]) {
  mpi_init(&argc, &argv);
  stencil_init();

  // print_mpi_info();

  MPI_Barrier(cart.comm);
  const double t1 = MPI_Wtime();

  const int s = stencil_run();

  /* waits for the slowest process before the clock stops */
  MPI_Barrier(cart.comm);
  const double t_usec = (MPI_Wtime() - t1) * 1e6;

  stencil_t *grid = gather_all();
  if (cart.my_rank == 0) {
    // printf("# steps = %d\n", s);
    // printf("# time = %g usecs.\n", t_usec);
    // printf("# gflops = %g\n", (6.0 * size_x * size_y * s) / (t_usec * 1000));
    printf(
        "stencil_size_x;stencil_size_y;halo_size;nb_procs;steps;time;Gflops\n");
    printf("%d;%d;%d;%d;%d;%g;%g\n", size_x, size_y, halo.width, world.nb_procs,
           s, t_usec, (6.0 * size_x * size_y * s) / (t_usec * 1000));
    // stencil_save(grid);
    free(grid);
  }

  stencil_free();
  mpi_deinit();
  return 0;
}
