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

static stencil_t*restrict global_values = NULL;
static stencil_t*restrict global_prev_values = NULL;

static stencil_t*restrict values = NULL;
static stencil_t*restrict prev_values = NULL;

static int size_x = STENCIL_SIZE;
static int size_y = STENCIL_SIZE;

static void stencil_init(int mpi_size)
{
    global_values = malloc(size_x * size_y * sizeof(stencil_t));
    global_prev_values = malloc(size_x * size_y * sizeof(stencil_t));

    // Check with & without aligned_alloc
    values = malloc((size_x+2 * size_y+2)/mpi_size * sizeof(stencil_t));
    prev_values = malloc((size_x+2 * size_y+2)/mpi_size * sizeof(stencil_t));
    
    int x, y;

    for(x = 0; x < size_x; x++)
    {
      for(y = 0; y < size_y; y++)
        {
          values[x + size_x * y] = 0.0;
        }
    }
  for(x = 0; x < size_x; x++)
    {
      values[x + size_x * 0] = x;
      values[x + size_x * (size_y - 1)] = size_x - x - 1;
    }
  for(y = 0; y < size_y; y++)
    {
      values[0 + size_x * y] = y;
      values[size_x - 1 + size_x * y] = size_y - y - 1;
    }

    memcpy(prev_values, values, size_x * size_y * sizeof(stencil_t));
}

static void stencil_free(void){
    free(values);
    free(prev_values);
}

static void stencil_display(int x0, int x1, int y0, int y1){
    // TODO :  gather for display
}

static void stencil_save(void){
    // TODO : gather for save
}

int main(int argc, char **argv){
  int required = MPI_THREAD_SINGLE;
  if (argc > 1){
    if (atoi(argv[1])){ // Need to find a proper way
      required = MPI_THREAD_MULTIPLE;
    }
  }
  
  int rank, size;
  int provided;

  MPI_Init_thread(&argc, &argv, required, provided);
  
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