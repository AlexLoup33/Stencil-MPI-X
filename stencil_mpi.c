#include "mpi.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define STENCIL_SIZE 30

typedef float stencil_t;

/** conduction coeff used in computation */
static const stencil_t alpha = 0.02;

/** threshold for convergence */
static const stencil_t epsilon = 0.0001;

/** max number of steps */
static const int stencil_max_steps = 100000;

static int size_x = STENCIL_SIZE;
static int size_y = STENCIL_SIZE;

static int local_x, local_y;
static int off_x, off_y;
static int W;

static stencil_t*restrict values = NULL;
static stencil_t*restrict prev_values = NULL;

static MPI_Comm cart;
static int nb_left, nb_right;
static int nb_prev, nb_next;
static MPI_Datatype col_type, row_type;

#define IDX(lx, ly) ((lx) + W * (ly))

int block_size(int n, int p, int c) {
  return n / p + (c < n % p ? 1 : 0);
}

int block_offset(int n, int p, int c) {
  return c * (n / p) + (c < n % p ? c : n % p);
}

static void stencil_init(const int dims[2], const int coords[2])
{
    local_x = block_size(size_x, dims[0], coords[0]);
    off_x = block_offset(size_x, dims[0], coords[0]);
    
    local_y = block_size(size_y, dims[1], coords[1]);
    off_y = block_offset(size_y, dims[1], coords[1]);

    W = local_x + 2;

    const size_t n = (size_t)W * (local_y + 2);
    values = malloc(n * sizeof(stencil_t));
    prev_values = malloc(n * sizeof(stencil_t));
    
    for (int ly = 0; ly < local_y + 2; ly++){
      for (int lx = 0; lx < local_x + 2; lx++){
        const int gx = off_x + lx - 1;
        const int gy = off_y + ly - 1;

        if (gx < 0 || gx >= size_x || gy < 0 || gy >= size_y){
          continue;
        }

        stencil_t v = 0.0;
        int border = 0;

        if (gy == 0) { v = gx; border = 1; }
        if (gy == size_y -1) { v = size_x - gx - 1; border = 1; }
        if (gx == 0) { v = gy; border = 1; }
        if (gx == size_x - 1) { v = size_y - gy - 1; border = 1; }
        if (border) { 
          values[IDX(lx, ly)] = v;
        }
      }
    }
    memcpy(prev_values, values, n * sizeof(stencil_t));
    
    MPI_Type_vector(local_y, 1, W, MPI_FLOAT, &col_type);
    MPI_Type_commit(&col_type);
    
    MPI_Type_contiguous(local_x, MPI_FLOAT, &row_type);
    MPI_Type_commit(&row_type);
}

static void stencil_free(void){
  MPI_Type_free(&row_type);
  MPI_Type_free(&col_type);

  free(values);
  free(prev_values);
}

static void stencil_gather(const stencil_t *src, int nprocs, const int dims[2]){
  int rank; 
  MPI_Comm_rank(cart, &rank);
  
  stencil_t *sendbuf = malloc((size_t)local_x * local_y * sizeof(stencil_t));

  for (int ly = 0; ly < local_y; ly++){
    memcpy(&sendbuf[ly * local_x], &src[IDX(1, ly+1)], local_x * sizeof(stencil_t));
  }

  int *counts = NULL, *displs = NULL;
  stencil_t *recvbuf = NULL;

  if (rank == 0){
    counts = malloc(nprocs * sizeof(int));
    displs = malloc(nprocs * sizeof(int));
    recvbuf = malloc((size_t)size_x * size_y * sizeof(stencil_t));

    int d = 0;
    for (int r = 0; r < nprocs; r++){
      int c[2];
      MPI_Cart_coords(cart, r, 2, c);
      counts[r] = block_size(size_x, dims[0], c[0]) * block_size(size_y, dims[1], c[1]);
      displs[r] = d;
      d += counts[r];
    }
  }

  MPI_Gatherv(sendbuf, local_x * local_y, MPI_FLOAT, recvbuf, counts, displs, MPI_FLOAT, 0, cart);
  free(sendbuf);

  stencil_t *global = NULL;
  if (rank == 0){
    global = malloc((size_t)size_x * size_y * sizeof(stencil_t));
    for (int r = 0; r < nprocs; r++){
      int c[2];
      MPI_Cart_coords(cart, r, 2, c);

      const int bx = block_size(size_x, dims[0], c[0]);
      const int by = block_size(size_y, dims[1], c[1]);
      const int ox = block_offset(size_x, dims[0], c[0]);
      const int oy = block_offset(size_y, dims[1], c[1]);

      for (int ly = 0; ly < by; ly++){
        memcpy(&global[ox + size_x * (oy + ly)], &recvbuf[displs[r] + ly * bx], bx * sizeof(stencil_t));
      }
    }
    free(recvbuf);
    free(counts);
    free(displs);
  }
  return global;
}



static void stencil_display(const stencil_t *global){
  for (int y = 0; y < size_y; y++){
    for (int x = 0; x < size_x; x++){
      printf("%8.5g ", global[x + size_x * y]);
    }
    printf("\n");
  }
}

static void stencil_save(void){
    // TODO : gather for save
}

int main(int argc, char **argv){
  int required = MPI_THREAD_SINGLE;
  if (argc > 1){
    if (atoi(argv[1])){ // Need to find a proper way
      required = MPI_THREAD_FUNNELED;
    }
  }
  
  int rank, size;
  int provided;

  MPI_Init_thread(&argc, &argv, required, &provided);
  
  if (provided < required){
    perror("Not enought threads provided\n");
    return EXIT_FAILURE;
  }

  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  // MPI Cart
  int dims[] = {0, 0};
  MPI_Dims_create(size, 2, dims);

  int periodics[] = {0, 0};

  MPI_Comm mpi_cart;
  MPI_Cart_create(MPI_COMM_WORLD, dims, 2, periodics, 1, &mpi_cart);

  int coords[2];
  MPI_Cart_coords(mpi_cart, rank, 2, coords);
  
  int cart_rank;
  MPI_Cart_rank(mpi_cart, coords, &cart_rank);

  // Stencil Init according to cart size

  printf("# init: \n");
  // stencil_display(...)

  struct timespec t1, t2;
  int s;
  clock_gettime(CLOCK_MONOTONIC, &t1);
  // COMPUTE
  clock_gettime(CLOCK_MONOTONIC, &t2);
  const double t_usec = (t2.tv_sec - t1.tv_sec) * 1000000.0 + (t2.tv_nsec - t1.tv_nsec) / 1000.0;
  printf("# steps= %d\n", s);
  printf("# time = %g usecs.\n", t_usec);
  printf("# gflops = %g\n", (6.0 * size_x * size_y * s) / (t_usec * 1000));


  // stencil_display(...)
  // stencil_save(...)
  // stencil_free();

  MPI_Finalize();
  return EXIT_SUCCESS;
}