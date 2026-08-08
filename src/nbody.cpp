#include <hip/hip_runtime.h>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <chrono>
#include <cstring>
#include <cstdlib>

// Error checking macro
#define HIP_CHECK(call)                                                                        \
	do                                                                                           \
	{                                                                                            \
		hipError_t err = call;                                                                     \
		if (err != hipSuccess)                                                                     \
		{                                                                                          \
			fprintf(stderr, "HIP error at %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
			exit(EXIT_FAILURE);                                                                      \
		}                                                                                          \
	} while (0)

int g_block_size = 256; // Global block size for kernels (configurable)

// Barnes-Hut octree node structure
struct OctreeNode
{
	double center_x, center_y, center_z;  // Center of mass
	double total_mass;                     // Total mass in this node
	double min_x, min_y, min_z;           // Bounding box min
	double max_x, max_y, max_z;           // Bounding box max
	int children[8];                       // Indices of child nodes (-1 if none)
	int body_index;                        // Index of body if leaf (-1 if internal)
	int count;                             // Number of bodies in subtree
};

// Barnes-Hut parameters
namespace bh_param
{
	const double theta = 0.5;  // Opening angle criterion (smaller = more accurate, slower)
	const int max_nodes = 100000;  // Maximum octree nodes
}

namespace param
{
	const int n_steps = 200000;
	const double dt = 60;
	const double eps = 1e-3;
	const double G = 6.674e-11;
	__device__ __host__ inline double gravity_device_mass(double m0, double t)
	{
		#ifdef __HIP_DEVICE_COMPILE__
		return m0 + 0.5 * m0 * ::fabs(::sin(t / 6000.0));
		#else
		return m0 + 0.5 * m0 * fabs(sin(t / 6000));
		#endif
	}
	const double planet_radius = 1e7;
	const double missile_speed = 1e6;
	__device__ __host__ inline double get_missile_cost(double t) { return 1e5 + 1e3 * t; }
} // namespace param

void read_input(const char *filename, int &n, int &planet, int &asteroid,
								std::vector<double> &qx, std::vector<double> &qy, std::vector<double> &qz,
								std::vector<double> &vx, std::vector<double> &vy, std::vector<double> &vz,
								std::vector<double> &m, std::vector<std::string> &type)
{
	std::ifstream fin(filename);
	if (!fin)
	{
		fprintf(stderr, "Error: Cannot open input file %s\n", filename);
		exit(EXIT_FAILURE);
	}

	fin >> n >> planet >> asteroid;

	if (n <= 0 || planet < 0 || planet >= n || asteroid < 0 || asteroid >= n)
	{
		fprintf(stderr, "Error: Invalid input n=%d, planet=%d, asteroid=%d\n", n, planet, asteroid);
		exit(EXIT_FAILURE);
	}

	qx.resize(n);
	qy.resize(n);
	qz.resize(n);
	vx.resize(n);
	vy.resize(n);
	vz.resize(n);
	m.resize(n);
	type.resize(n);
	for (int i = 0; i < n; i++)
	{
		fin >> qx[i] >> qy[i] >> qz[i] >> vx[i] >> vy[i] >> vz[i] >> m[i] >> type[i];
	}
}

void write_output(const char *filename, double min_dist, int hit_time_step,
									int gravity_device_id, double missile_cost)
{
	std::ofstream fout(filename);
	fout << std::scientific
			 << std::setprecision(std::numeric_limits<double>::digits10 + 1) << min_dist
			 << '\n'
			 << hit_time_step << '\n'
			 << gravity_device_id << ' ' << missile_cost << '\n';
}

// Barnes-Hut: Compute bounding box
__global__ void compute_bounding_box(int n, const double *qx, const double *qy, const double *qz,
																		 double *min_x, double *min_y, double *min_z,
																		 double *max_x, double *max_y, double *max_z)
{
	__shared__ double s_min_x[256], s_min_y[256], s_min_z[256];
	__shared__ double s_max_x[256], s_max_y[256], s_max_z[256];
	
	int tid = threadIdx.x;
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	
	// Initialize with large/small values
	double local_min_x = 1e30, local_min_y = 1e30, local_min_z = 1e30;
	double local_max_x = -1e30, local_max_y = -1e30, local_max_z = -1e30;
	
	if (i < n)
	{
		local_min_x = local_max_x = qx[i];
		local_min_y = local_max_y = qy[i];
		local_min_z = local_max_z = qz[i];
	}
	
	s_min_x[tid] = local_min_x;
	s_min_y[tid] = local_min_y;
	s_min_z[tid] = local_min_z;
	s_max_x[tid] = local_max_x;
	s_max_y[tid] = local_max_y;
	s_max_z[tid] = local_max_z;
	__syncthreads();
	
	// Reduction in shared memory
	for (int s = blockDim.x / 2; s > 0; s >>= 1)
	{
		if (tid < s)
		{
			s_min_x[tid] = fmin(s_min_x[tid], s_min_x[tid + s]);
			s_min_y[tid] = fmin(s_min_y[tid], s_min_y[tid + s]);
			s_min_z[tid] = fmin(s_min_z[tid], s_min_z[tid + s]);
			s_max_x[tid] = fmax(s_max_x[tid], s_max_x[tid + s]);
			s_max_y[tid] = fmax(s_max_y[tid], s_max_y[tid + s]);
			s_max_z[tid] = fmax(s_max_z[tid], s_max_z[tid + s]);
		}
		__syncthreads();
	}
	
	// Block result to global atomics
	if (tid == 0)
	{
		// Use atomicCAS for double min/max
		unsigned long long *addr_min_x = (unsigned long long*)min_x;
		unsigned long long *addr_min_y = (unsigned long long*)min_y;
		unsigned long long *addr_min_z = (unsigned long long*)min_z;
		unsigned long long *addr_max_x = (unsigned long long*)max_x;
		unsigned long long *addr_max_y = (unsigned long long*)max_y;
		unsigned long long *addr_max_z = (unsigned long long*)max_z;
		
		unsigned long long old, assumed;
		
		// Atomic min for min_x
		old = *addr_min_x;
		do {
			assumed = old;
			old = atomicCAS(addr_min_x, assumed,
											__double_as_longlong(fmin(s_min_x[0], __longlong_as_double(assumed))));
		} while (assumed != old);
		
		// Atomic min for min_y
		old = *addr_min_y;
		do {
			assumed = old;
			old = atomicCAS(addr_min_y, assumed,
											__double_as_longlong(fmin(s_min_y[0], __longlong_as_double(assumed))));
		} while (assumed != old);
		
		// Atomic min for min_z
		old = *addr_min_z;
		do {
			assumed = old;
			old = atomicCAS(addr_min_z, assumed,
											__double_as_longlong(fmin(s_min_z[0], __longlong_as_double(assumed))));
		} while (assumed != old);
		
		// Atomic max for max_x
		old = *addr_max_x;
		do {
			assumed = old;
			old = atomicCAS(addr_max_x, assumed,
											__double_as_longlong(fmax(s_max_x[0], __longlong_as_double(assumed))));
		} while (assumed != old);
		
		// Atomic max for max_y
		old = *addr_max_y;
		do {
			assumed = old;
			old = atomicCAS(addr_max_y, assumed,
											__double_as_longlong(fmax(s_max_y[0], __longlong_as_double(assumed))));
		} while (assumed != old);
		
		// Atomic max for max_z
		old = *addr_max_z;
		do {
			assumed = old;
			old = atomicCAS(addr_max_z, assumed,
											__double_as_longlong(fmax(s_max_z[0], __longlong_as_double(assumed))));
		} while (assumed != old);
	}
}

// ============ GPU-Based Cell List for O(n) complexity ============

// Structure to hold cell metadata
struct CellData {
	int start;   // Start index in sorted particle array
	int count;   // Number of particles in cell
};

// Kernel 1: Assign particles to cells and count particles per cell
__global__ void assign_particles_to_cells(int n, const double *qx, const double *qy, const double *qz,
																					int *cell_ids, int *cell_counts,
																					int grid_dim, double cell_size,
																					double min_x, double min_y, double min_z)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	
	// Compute cell indices
	int cx = (int)((qx[i] - min_x) / cell_size);
	int cy = (int)((qy[i] - min_y) / cell_size);
	int cz = (int)((qz[i] - min_z) / cell_size);
	
	// Clamp to grid bounds
	cx = max(0, min(cx, grid_dim - 1));
	cy = max(0, min(cy, grid_dim - 1));
	cz = max(0, min(cz, grid_dim - 1));
	
	// Linear cell ID
	int cell_id = cx * grid_dim * grid_dim + cy * grid_dim + cz;
	cell_ids[i] = cell_id;
	
	// Atomic count
	atomicAdd(&cell_counts[cell_id], 1);
}

// Kernel 2: Build particle index array for each cell
__global__ void build_cell_particle_lists(int n, const int *cell_ids, int *particle_indices,
																					const CellData *cells, int *cell_offsets)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	
	int cell_id = cell_ids[i];
	int pos = atomicAdd(&cell_offsets[cell_id], 1);
	particle_indices[cells[cell_id].start + pos] = i;
}

// Kernel 3: Compute accelerations using cell lists (proper O(n) with neighbor cells)
__global__ void compute_accelerations_celllist(int n, const double *qx, const double *qy, const double *qz,
																							  const double *m, const int *is_device,
																							  const int *cell_ids, const int *particle_indices,
																							  const CellData *cells,
																							  double *ax, double *ay, double *az, double t,
																							  int grid_dim, double cell_size,
																							  double min_x, double min_y, double min_z)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	
	double qi_x = qx[i];
	double qi_y = qy[i];
	double qi_z = qz[i];
	double ax_i = 0.0, ay_i = 0.0, az_i = 0.0;
	
	// Find my cell
	int my_cell_id = cell_ids[i];
	int my_cx = my_cell_id / (grid_dim * grid_dim);
	int my_cy = (my_cell_id % (grid_dim * grid_dim)) / grid_dim;
	int my_cz = my_cell_id % grid_dim;
	
	// Iterate over 27 neighboring cells (3x3x3)
	for (int dx = -1; dx <= 1; dx++) {
		for (int dy = -1; dy <= 1; dy++) {
			for (int dz = -1; dz <= 1; dz++) {
				int nx = my_cx + dx;
				int ny = my_cy + dy;
				int nz = my_cz + dz;
				
				// Check bounds
				if (nx < 0 || nx >= grid_dim || ny < 0 || ny >= grid_dim || nz < 0 || nz >= grid_dim)
					continue;
				
				int neighbor_cell_id = nx * grid_dim * grid_dim + ny * grid_dim + nz;
				const CellData &cell = cells[neighbor_cell_id];
				
				// Iterate only over particles in this neighboring cell
				for (int idx = 0; idx < cell.count; idx++) {
					int j = particle_indices[cell.start + idx];
					if (j == i) continue;
					
					double mj = m[j];
					if (is_device[j])
						mj = param::gravity_device_mass(mj, t);
					
					double dx_val = qx[j] - qi_x;
					double dy_val = qy[j] - qi_y;
					double dz_val = qz[j] - qi_z;
					double dist_sq = dx_val * dx_val + dy_val * dy_val + dz_val * dz_val + param::eps * param::eps;
					double inv_dist = rsqrt(dist_sq);
					double inv_dist3 = inv_dist * inv_dist * inv_dist;
					double force = param::G * mj * inv_dist3;
					
					ax_i += force * dx_val;
					ay_i += force * dy_val;
					az_i += force * dz_val;
				}
			}
		}
	}
	
	ax[i] = ax_i;
	ay[i] = ay_i;
	az[i] = az_i;
}

// NEW: Fused compute that iterates over the particle_indices array (sorted by cell)
// Each thread processes one entry p in particle_indices (p from 0..n-1), retrieves the
// original index j = particle_indices[p], finds its cell via cell_ids[j], then iterates
// neighbor cells via cells[...] and computes forces, writing directly into ax[j],ay[j],az[j].
// This eliminates a separate reorder/scatter kernel pair by computing into the final output.
__global__ void compute_accelerations_celllist_fused(int n,
													 const double * __restrict__ qx,
													 const double * __restrict__ qy,
													 const double * __restrict__ qz,
													 const double * __restrict__ m,
													 const int * __restrict__ is_device,
													 const int * __restrict__ cell_ids,
													 const int * __restrict__ particle_indices,
													 const CellData * __restrict__ cells,
													 double * __restrict__ ax,
													 double * __restrict__ ay,
													 double * __restrict__ az,
													 double t,
													 int grid_dim,
													 double cell_size,
													 double min_x, double min_y, double min_z)
{
	int p = blockIdx.x * blockDim.x + threadIdx.x;
	if (p >= n) return;

	int i = particle_indices[p]; // original particle index

	double qi_x = qx[i];
	double qi_y = qy[i];
	double qi_z = qz[i];
	double ax_i = 0.0, ay_i = 0.0, az_i = 0.0;

	// Find my cell via cell_ids of original index
	int my_cell_id = cell_ids[i];
	int my_cx = my_cell_id / (grid_dim * grid_dim);
	int my_cy = (my_cell_id % (grid_dim * grid_dim)) / grid_dim;
	int my_cz = my_cell_id % grid_dim;

	// Iterate over 27 neighboring cells (3x3x3)
	for (int dx = -1; dx <= 1; dx++) {
		for (int dy = -1; dy <= 1; dy++) {
			for (int dz = -1; dz <= 1; dz++) {
				int nx = my_cx + dx;
				int ny = my_cy + dy;
				int nz = my_cz + dz;

				// Check bounds
				if (nx < 0 || nx >= grid_dim || ny < 0 || ny >= grid_dim || nz < 0 || nz >= grid_dim)
					continue;

				int neighbor_cell_id = nx * grid_dim * grid_dim + ny * grid_dim + nz;
				const CellData &cell = cells[neighbor_cell_id];

				// Iterate only over particles in this neighboring cell
				for (int idx = 0; idx < cell.count; idx++) {
					int j = particle_indices[cell.start + idx];
					if (j == i) continue;

					double mj = m[j];
					if (is_device[j])
						mj = param::gravity_device_mass(mj, t);

					double dx_val = qx[j] - qi_x;
					double dy_val = qy[j] - qi_y;
					double dz_val = qz[j] - qi_z;
					double dist_sq = dx_val * dx_val + dy_val * dy_val + dz_val * dz_val + param::eps * param::eps;
					double inv_dist = rsqrt(dist_sq);
					double inv_dist3 = inv_dist * inv_dist * inv_dist;
					double force = param::G * mj * inv_dist3;

					ax_i += force * dx_val;
					ay_i += force * dy_val;
					az_i += force * dz_val;
				}
			}
		}
	}

	// Write back directly to the original index
	ax[i] = ax_i;
	ay[i] = ay_i;
	az[i] = az_i;
}

	// Simple Hillis-Steele inclusive scan step: dst[i] = src[i] + (i>=stride ? src[i-stride] : 0)
	__global__ void hillis_steele_scan_step(const int *src, int *dst, int n, int stride)
	{
		int i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= n) return;
		int val = src[i];
		if (i >= stride) val += src[i - stride];
		dst[i] = val;
	}

	// Build CellData from inclusive prefix-sum and original counts: start = (i==0)?0:inclusive[i-1]; count = counts[i]
	__global__ void build_cells_from_inclusive(const int *inclusive_prefix, const int *counts, CellData *cells, int n)
	{
		int i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= n) return;
		int start = (i == 0) ? 0 : inclusive_prefix[i - 1];
		cells[i].start = start;
		cells[i].count = counts[i];
	}

// Barnes-Hut: Compute accelerations using octree (simplified direct n-body for now)
// Full octree construction on GPU is complex, so we'll use a hybrid approach:
// Build tree on CPU, transfer to GPU, use for force calculation
__global__ void compute_accelerations_bh(int n, const double *qx, const double *qy, const double *qz,
																				 const double *m, const int *is_device, 
																				 double *ax, double *ay, double *az, double t,
																				 double theta)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;

	double qi_x = qx[i];
	double qi_y = qy[i];
	double qi_z = qz[i];
	double ax_i = 0.0, ay_i = 0.0, az_i = 0.0;
	
	// For now, use direct summation but with better memory access
	// TODO: Implement full Barnes-Hut tree traversal
	for (int j = 0; j < n; j++)
	{
		if (j == i)
			continue;
			
		double mj = m[j];
		if (is_device[j])
		{
			mj = param::gravity_device_mass(mj, t);
		}
		
		double dx = qx[j] - qi_x;
		double dy = qy[j] - qi_y;
		double dz = qz[j] - qi_z;
		double dist_sq = dx * dx + dy * dy + dz * dz + param::eps * param::eps;
		double dist3 = dist_sq * sqrt(dist_sq);
		ax_i += param::G * mj * dx / dist3;
		ay_i += param::G * mj * dy / dist3;
		az_i += param::G * mj * dz / dist3;
	}

	ax[i] = ax_i;
	ay[i] = ay_i;
	az[i] = az_i;
}

// Per-block inclusive scan using shared memory. Writes per-element inclusive into `out` and
// the block total into `block_sums[blockIdx.x]`. Launch with blockDim.x == threads and
// shared memory size at least threads * sizeof(int).
__global__ void block_inclusive_scan(const int *in, int *out, int *block_sums, int n)
{
	extern __shared__ int s[];
	int tid = threadIdx.x;
	int block_start = blockIdx.x * blockDim.x;
	int gid = block_start + tid;

	int val = (gid < n) ? in[gid] : 0;
	s[tid] = val;
	__syncthreads();

	for (int offset = 1; offset < blockDim.x; offset <<= 1)
	{
		int t = s[tid];
		if (tid >= offset) t += s[tid - offset];
		__syncthreads();
		s[tid] = t;
		__syncthreads();
	}

	if (gid < n) out[gid] = s[tid];
	// Store block total into block_sums. We write from the last shared slot
	// (blockDim.x-1). Threads with gid >= n previously wrote 0 into s[], so
	// s[blockDim.x-1] contains the block total even for partial blocks.
	if (tid == blockDim.x - 1) {
		block_sums[blockIdx.x] = s[tid];
	}
}

// Inclusive scan of a small array (block sums). Launch with single block and threads >= num_blocks.
__global__ void small_inclusive_scan(const int *in, int *out, int n)
{
	extern __shared__ int s[];
	int tid = threadIdx.x;
	if (tid < n) s[tid] = in[tid]; else s[tid] = 0;
	__syncthreads();
	for (int offset = 1; offset < blockDim.x; offset <<= 1)
	{
		int t = s[tid];
		if (tid >= offset) t += s[tid - offset];
		__syncthreads();
		s[tid] = t;
		__syncthreads();
	}
	if (tid < n) out[tid] = s[tid];
}

// Convert inclusive array to exclusive by shifting right
__global__ void inclusive_to_exclusive(const int *inclusive, int *exclusive, int n)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	exclusive[i] = (i == 0) ? 0 : inclusive[i - 1];
}

// Add block-prefix to each element
__global__ void add_block_prefix(int *out, const int *block_prefix, int n)
{
	int gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= n) return;
	int add = block_prefix[blockIdx.x];
	out[gid] += add;
}

// Optimized GPU kernel with shared memory tiling
__global__ void compute_accelerations(int n, const double *qx, const double *qy, const double *qz,
																			const double *m, const int *is_device, double *ax, double *ay, double *az, double t)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;

	// Shared memory for tiled computation
	extern __shared__ double shared_mem[];
	double *s_qx = shared_mem;
	double *s_qy = &shared_mem[blockDim.x];
	double *s_qz = &shared_mem[2 * blockDim.x];
	double *s_m = &shared_mem[3 * blockDim.x];
	int *s_is_device = (int *)&shared_mem[4 * blockDim.x];

	double qi_x = qx[i];
	double qi_y = qy[i];
	double qi_z = qz[i];
	double ax_i = 0.0, ay_i = 0.0, az_i = 0.0;

	// Process bodies in tiles
	for (int tile = 0; tile < (n + blockDim.x - 1) / blockDim.x; tile++)
	{
		int j = tile * blockDim.x + threadIdx.x;
		
		// Load tile into shared memory
		if (j < n)
		{
			s_qx[threadIdx.x] = qx[j];
			s_qy[threadIdx.x] = qy[j];
			s_qz[threadIdx.x] = qz[j];
			s_m[threadIdx.x] = m[j];
			s_is_device[threadIdx.x] = is_device[j];
		}
		__syncthreads();

		// Compute forces from bodies in this tile
		int tile_size = min(blockDim.x, n - tile * blockDim.x);
		#pragma unroll 4
		for (int k = 0; k < tile_size; k++)
		{
			int j_global = tile * blockDim.x + k;
			if (j_global == i)
				continue;

			double mj = s_m[k];
			if (s_is_device[k])
				mj = param::gravity_device_mass(mj, t);
			
			double dx = s_qx[k] - qi_x;
			double dy = s_qy[k] - qi_y;
			double dz = s_qz[k] - qi_z;
			double dist_sq = dx * dx + dy * dy + dz * dz + param::eps * param::eps;
			double inv_dist = rsqrt(dist_sq);
			double inv_dist3 = inv_dist * inv_dist * inv_dist;
			double force = param::G * mj * inv_dist3;
			
			ax_i += force * dx;
			ay_i += force * dy;
			az_i += force * dz;
		}
		__syncthreads();
	}

	ax[i] = ax_i;
	ay[i] = ay_i;
	az[i] = az_i;
}

// GPU kernel to update velocities
__global__ void update_velocities(int n, double *vx, double *vy, double *vz,
																	const double *ax, const double *ay, const double *az)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	vx[i] += ax[i] * param::dt;
	vy[i] += ay[i] * param::dt;
	vz[i] += az[i] * param::dt;
}

// GPU kernel to update positions
__global__ void update_positions(int n, double *qx, double *qy, double *qz,
																 const double *vx, const double *vy, const double *vz)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	qx[i] += vx[i] * param::dt;
	qy[i] += vy[i] * param::dt;
	qz[i] += vz[i] * param::dt;
}

// GPU kernel to check collision and update hit step atomically
__global__ void check_collision(const double *qx, const double *qy, const double *qz,
																int planet, int asteroid, double radius, int *hit_step, int step)
{
	if (threadIdx.x == 0 && blockIdx.x == 0)
	{
		double dx = qx[planet] - qx[asteroid];
		double dy = qy[planet] - qy[asteroid];
		double dz = qz[planet] - qz[asteroid];
		double dist_sq = dx * dx + dy * dy + dz * dz;
		
		if (dist_sq < radius * radius)
		{
			atomicMin(hit_step, step);
		}
	}
}

// Combined kernel: compute distance, track min, and check collision
__global__ void compute_distance_and_check(const double *qx, const double *qy, const double *qz,
																					 int planet, int asteroid, double *min_dist, 
																					 double collision_radius, int *hit_step, int step)
{
	if (threadIdx.x == 0 && blockIdx.x == 0)
	{
		double dx = qx[planet] - qx[asteroid];
		double dy = qy[planet] - qy[asteroid];
		double dz = qz[planet] - qz[asteroid];
		double dist_sq = dx * dx + dy * dy + dz * dz;
		double dist = sqrt(dist_sq);
		
		// Update minimum distance atomically
		unsigned long long *addr_as_ull = (unsigned long long *)min_dist;
		unsigned long long old = *addr_as_ull, assumed;
		do {
			assumed = old;
			old = atomicCAS(addr_as_ull, assumed,
											__double_as_longlong(fmin(dist, __longlong_as_double(assumed))));
		} while (assumed != old);
		
		// Check collision
		if (collision_radius > 0 && dist_sq < collision_radius * collision_radius)
		{
			atomicMin(hit_step, step);
		}
	}
}

// GPU kernel to compute distance and update minimum atomically
__global__ void compute_and_track_min_distance(const double *qx, const double *qy, const double *qz,
																							 int planet, int asteroid, double *min_dist)
{
	if (threadIdx.x == 0 && blockIdx.x == 0)
	{
		double dx = qx[planet] - qx[asteroid];
		double dy = qy[planet] - qy[asteroid];
		double dz = qz[planet] - qz[asteroid];
		double dist = sqrt(dx * dx + dy * dy + dz * dz);
		
		// Atomic min for double using compare-and-swap
		unsigned long long *addr_as_ull = (unsigned long long *)min_dist;
		unsigned long long old = *addr_as_ull, assumed;
		do {
			assumed = old;
			old = atomicCAS(addr_as_ull, assumed,
											__double_as_longlong(fmin(dist, __longlong_as_double(assumed))));
		} while (assumed != old);
	}
}

// GPU kernel to compute distance between two bodies
__global__ void compute_distance(const double *qx, const double *qy, const double *qz,
																 int planet, int asteroid, double *result)
{
	if (threadIdx.x == 0 && blockIdx.x == 0)
	{
		double dx = qx[planet] - qx[asteroid];
		double dy = qy[planet] - qy[asteroid];
		double dz = qz[planet] - qz[asteroid];
		*result = sqrt(dx * dx + dy * dy + dz * dz);
	}
}

// Combined kernel: check collision AND missile hit in one launch to reduce overhead
__global__ void check_collision_and_missile(const double *qx, const double *qy, const double *qz,
																						int planet, int asteroid, int device,
																						double *min_dist, double collision_radius,
																						int *collision_step, int *missile_step, int step)
{
	if (threadIdx.x == 0 && blockIdx.x == 0)
	{
		// Check asteroid-planet collision
		double dx_pa = qx[planet] - qx[asteroid];
		double dy_pa = qy[planet] - qy[asteroid];
		double dz_pa = qz[planet] - qz[asteroid];
		double dist_pa = sqrt(dx_pa * dx_pa + dy_pa * dy_pa + dz_pa * dz_pa);
		
		// Update minimum distance
		unsigned long long *addr_as_ull = (unsigned long long *)min_dist;
		unsigned long long old = *addr_as_ull, assumed;
		do {
			assumed = old;
			old = atomicCAS(addr_as_ull, assumed,
											__double_as_longlong(fmin(dist_pa, __longlong_as_double(assumed))));
		} while (assumed != old);
		
		// Check collision
		if (dist_pa < collision_radius)
		{
			atomicMin(collision_step, step);
		}
		
		// Check missile hit (only if device index valid and not already hit)
		if (device >= 0 && *missile_step > param::n_steps)
		{
			double dx_pd = qx[planet] - qx[device];
			double dy_pd = qy[planet] - qy[device];
			double dz_pd = qz[planet] - qz[device];
			double dist_pd = sqrt(dx_pd * dx_pd + dy_pd * dy_pd + dz_pd * dz_pd);
			
			double missile_travel_dist = step * param::dt * param::missile_speed;
			if (missile_travel_dist >= dist_pd)
			{
				atomicMin(missile_step, step);
			}
		}
	}
}

// GPU kernel to check if missile has hit the device
// Missile travels: step * dt * missile_speed
// Hit when: step * dt * missile_speed >= dist(planet, device)
__global__ void check_missile_hit(const double *qx, const double *qy, const double *qz,
																	 int planet, int device, int step, int *hit_step)
{
	if (threadIdx.x == 0 && blockIdx.x == 0)
	{
		// Only update if not already hit
		if (*hit_step > param::n_steps) 
		{
			double dx = qx[planet] - qx[device];
			double dy = qy[planet] - qy[device];
			double dz = qz[planet] - qz[device];
			double dist = sqrt(dx * dx + dy * dy + dz * dz);
			
			double missile_travel_dist = step * param::dt * param::missile_speed;
			if (missile_travel_dist >= dist)
			{
				atomicMin(hit_step, step);
			}
		}
	}
}

// Fused kernel: update velocities and positions in one pass
__global__ void update_velocity_position(int n, double *qx, double *qy, double *qz,
																				 double *vx, double *vy, double *vz,
																				 const double *ax, const double *ay, const double *az)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	
	// Update velocity
	vx[i] += ax[i] * param::dt;
	vy[i] += ay[i] * param::dt;
	vz[i] += az[i] * param::dt;
	
	// Update position
	qx[i] += vx[i] * param::dt;
	qy[i] += vy[i] * param::dt;
	qz[i] += vz[i] * param::dt;
}

void run_step_gpu(int step, int n, double *d_qx, double *d_qy, double *d_qz,
					double *d_vx, double *d_vy, double *d_vz, const double *d_m, const int *d_is_device,
					double *d_ax, double *d_ay, double *d_az,
					int *d_cell_ids = nullptr, int *d_cell_counts = nullptr,
					CellData *d_cells = nullptr, int *d_particle_indices = nullptr,
					int *d_cell_offsets = nullptr, int *d_cell_counts_copy = nullptr, int *d_scan_tmp = nullptr,
                        int *d_block_sums = nullptr, int *d_block_prefix = nullptr, hipStream_t stream = 0)
{
	int block_size = g_block_size;
	int num_blocks = (n + block_size - 1) / block_size;
	double t = step * param::dt;

	// Use cell list for large n (proper O(n) with sorted particle lists)
	const bool use_cell_list = (n >= 400 && d_cell_ids != nullptr);
	
	if (use_cell_list) {
		// Cell list parameters
		const double bound = 1e15;
		const int grid_dim = 20;  // 20x20x20 = 8000 cells
		const double cell_size = 2.0 * bound / grid_dim;
		const int num_cells = grid_dim * grid_dim * grid_dim;
		
		// Reset cell counts
		hipMemsetAsync(d_cell_counts, 0, num_cells * sizeof(int), stream);
		hipMemsetAsync(d_cell_offsets, 0, num_cells * sizeof(int), stream);
		
		// Step 1: Assign particles to cells and count
		hipLaunchKernelGGL(assign_particles_to_cells, dim3(num_blocks), dim3(block_size), 0, stream,
											 n, d_qx, d_qy, d_qz, d_cell_ids, d_cell_counts,
											 grid_dim, cell_size, -bound, -bound, -bound);
		
		// Step 2: Build prefix sum for cell starts on device (GPU) to avoid host synchronization
		// Copy counts to a preserved buffer on device (device->device copy) so we can scan without losing counts
		hipMemcpyAsync(d_cell_counts_copy, d_cell_counts, num_cells * sizeof(int), hipMemcpyDeviceToDevice, stream);

		// Build prefix sum for cell starts on device. If caller provided block-prefix buffers
		// do a two-pass block scan; otherwise fall back to the iterative Hillis-Steele scan.
		int threads_scan = g_block_size;
		int blocks_scan = (num_cells + threads_scan - 1) / threads_scan;

		if (d_block_sums != nullptr && d_block_prefix != nullptr) {
			// 1) per-block inclusive scan: reads d_cell_counts_copy -> writes per-element inclusive into d_cell_offsets
			hipLaunchKernelGGL(block_inclusive_scan, dim3(blocks_scan), dim3(threads_scan), threads_scan * sizeof(int), stream,
								d_cell_counts_copy, d_cell_offsets, d_block_sums, num_cells);

			// 2) scan block sums (small array) into block_prefix_inclusive
			int threads_small = 1; while (threads_small < blocks_scan) threads_small <<= 1;
			hipLaunchKernelGGL(small_inclusive_scan, dim3(1), dim3(threads_small), threads_small * sizeof(int), stream,
								d_block_sums, d_block_prefix, blocks_scan);

			// 3) convert inclusive block prefix to exclusive
			hipLaunchKernelGGL(inclusive_to_exclusive, dim3((blocks_scan + g_block_size - 1)/g_block_size), dim3(g_block_size), 0, stream,
								d_block_prefix, d_block_sums, blocks_scan);

			// 4) add exclusive block-prefix to each element in d_cell_offsets
			hipLaunchKernelGGL(add_block_prefix, dim3(blocks_scan), dim3(threads_scan), 0, stream,
								d_cell_offsets, d_block_sums, num_cells);

			// Now build CellData from per-element inclusive prefix (d_cell_offsets) and counts
			hipLaunchKernelGGL(build_cells_from_inclusive, dim3((num_cells + g_block_size - 1)/g_block_size), dim3(g_block_size), 0, stream,
								d_cell_offsets, d_cell_counts_copy, d_cells, num_cells);

			// After constructing CellData, reset d_cell_offsets to zero so that
			// build_cell_particle_lists can use it as per-cell atomic counters
			HIP_CHECK(hipMemsetAsync(d_cell_offsets, 0, num_cells * sizeof(int), stream));
		} else {
			// Fallback: iterative Hillis-Steele inclusive scan on device
			int *src = d_cell_counts_copy;
			int *dst = d_scan_tmp;
			for (int stride = 1; stride < num_cells; stride <<= 1) {
				hipLaunchKernelGGL(hillis_steele_scan_step, dim3(blocks_scan), dim3(threads_scan), 0, stream,
									src, dst, num_cells, stride);
				// swap
				int *tmp = src; src = dst; dst = tmp;
			}
			// 'src' now points to inclusive prefix array; build CellData (exclusive start + count) from it
			// Use the original counts array (d_cell_counts) here — d_cell_counts_copy has been used
			// as the scan source and may no longer contain the original counts.
			hipLaunchKernelGGL(build_cells_from_inclusive, dim3((num_cells + g_block_size - 1)/g_block_size), dim3(g_block_size), 0, stream,
								src, d_cell_counts, d_cells, num_cells);
		}
		
		// Step 3: Build particle index lists for each cell

		hipLaunchKernelGGL(build_cell_particle_lists, dim3(num_blocks), dim3(block_size), 0, stream,
							 n, d_cell_ids, d_particle_indices, d_cells, d_cell_offsets);

		// Step 4: Compute accelerations using cell lists
		// Use fused kernel that computes directly into final ax/ay/az (avoids separate reorder/scatter)
		hipLaunchKernelGGL(compute_accelerations_celllist_fused, dim3(num_blocks), dim3(block_size), 0, stream,
						     n, d_qx, d_qy, d_qz, d_m, d_is_device,
						     d_cell_ids, d_particle_indices, d_cells,
						     d_ax, d_ay, d_az, t,
						     grid_dim, cell_size, -bound, -bound, -bound);
	} else {
		// Use shared memory tiling for small/medium n
		size_t shared_mem_size = 4 * block_size * sizeof(double) + block_size * sizeof(int);
		hipLaunchKernelGGL(compute_accelerations, dim3(num_blocks), dim3(block_size), shared_mem_size, stream,
											 n, d_qx, d_qy, d_qz, d_m, d_is_device, d_ax, d_ay, d_az, t);
	}

	// Fused velocity and position update
	hipLaunchKernelGGL(update_velocity_position, dim3(num_blocks), dim3(block_size), 0, stream,
										 n, d_qx, d_qy, d_qz, d_vx, d_vy, d_vz, d_ax, d_ay, d_az);
}

static bool parse_block_size_arg(int argc, char **argv) {
	for (int i = 1; i < argc - 1; ++i) {
		if (strcmp(argv[i], "--block-size") == 0) {
			int v = atoi(argv[i+1]);
			if (v > 0) { g_block_size = v; return true; }
		}
	}
	const char *env = getenv("BLOCK_SIZE");
	if (env) { int v = atoi(env); if (v > 0) { g_block_size = v; return true; } }
	return false;
}

int main(int argc, char **argv)
{
	if (argc < 3) {
		throw std::runtime_error("must supply at least 2 arguments: input output [--block-size N]");
	}

	// Allow optional block-size via arg or env
	parse_block_size_arg(argc, argv);

	auto start_time = std::chrono::high_resolution_clock::now();

	int n, planet, asteroid;
	std::vector<double> qx, qy, qz, vx, vy, vz, m;
	std::vector<std::string> type;

	read_input(argv[1], n, planet, asteroid, qx, qy, qz, vx, vy, vz, m, type);
	std::vector<int> is_device(n);
	
	size_t size = n * sizeof(double);
	size_t size_int = n * sizeof(int);
	
	// No step skipping - simulate every step for correctness
	const int copy_interval = 1000; // Check results periodically 
	
	// Setup GPU 0 for Problem 1
	HIP_CHECK(hipSetDevice(0));
	double *d0_qx, *d0_qy, *d0_qz, *d0_vx, *d0_vy, *d0_vz, *d0_m;
	double *d0_ax, *d0_ay, *d0_az;
	int *d0_is_device;
	double *d0_dist, *d0_min_dist;
	int *d0_hit_step;
	int *d0_missile_hit_step; // Track when missile hits device in Problem 3

	HIP_CHECK(hipMalloc(&d0_qx, size));
	HIP_CHECK(hipMalloc(&d0_qy, size));
	HIP_CHECK(hipMalloc(&d0_qz, size));
	HIP_CHECK(hipMalloc(&d0_vx, size));
	HIP_CHECK(hipMalloc(&d0_vy, size));
	HIP_CHECK(hipMalloc(&d0_vz, size));
	HIP_CHECK(hipMalloc(&d0_m, size));
	HIP_CHECK(hipMalloc(&d0_ax, size));
	HIP_CHECK(hipMalloc(&d0_ay, size));
	HIP_CHECK(hipMalloc(&d0_az, size));
	HIP_CHECK(hipMalloc(&d0_is_device, size_int));
	HIP_CHECK(hipMalloc(&d0_dist, sizeof(double)));
	HIP_CHECK(hipMalloc(&d0_min_dist, sizeof(double)));
	HIP_CHECK(hipMalloc(&d0_hit_step, sizeof(int)));
	HIP_CHECK(hipMalloc(&d0_missile_hit_step, sizeof(int)));
	
	// For Problem 3: track planet-device distance
	double *d0_device_dist;
	HIP_CHECK(hipMalloc(&d0_device_dist, sizeof(double)));
	
	// Cell list arrays for O(n) acceleration computation
	int *d0_cell_ids = nullptr, *d0_cell_counts = nullptr;
	int *d0_particle_indices = nullptr, *d0_cell_offsets = nullptr;
	CellData *d0_cells = nullptr;
	int *d0_cell_counts_copy = nullptr, *d0_scan_tmp = nullptr;
    int *d0_block_sums = nullptr, *d0_block_prefix = nullptr;
	
	if (n >= 400) {
		const int grid_dim = 20;
		const int num_cells = grid_dim * grid_dim * grid_dim;
		HIP_CHECK(hipMalloc(&d0_cell_ids, n * sizeof(int)));
		HIP_CHECK(hipMalloc(&d0_cell_counts, num_cells * sizeof(int)));
		HIP_CHECK(hipMalloc(&d0_cells, num_cells * sizeof(CellData)));
		HIP_CHECK(hipMalloc(&d0_particle_indices, n * sizeof(int)));
		HIP_CHECK(hipMalloc(&d0_cell_offsets, num_cells * sizeof(int)));
		// Temporary buffers for device-side prefix sum
		HIP_CHECK(hipMalloc(&d0_cell_counts_copy, num_cells * sizeof(int)));
		HIP_CHECK(hipMalloc(&d0_scan_tmp, num_cells * sizeof(int)));

		// Allocate per-block scan temporaries (blocks_scan depends on num_cells)
		int threads_scan_local = 256;
		int blocks_scan_local = (num_cells + threads_scan_local - 1) / threads_scan_local;
		HIP_CHECK(hipMalloc(&d0_block_sums, blocks_scan_local * sizeof(int)));
		HIP_CHECK(hipMalloc(&d0_block_prefix, blocks_scan_local * sizeof(int)));
	}

	// Setup GPU 1 for Problem 2
	HIP_CHECK(hipSetDevice(1));
	double *d1_qx, *d1_qy, *d1_qz, *d1_vx, *d1_vy, *d1_vz, *d1_m;
	double *d1_ax, *d1_ay, *d1_az;
	int *d1_is_device;
	int *d1_hit_step;
	double *d1_min_dist; // Dummy for combined kernel
	int *d1_missile_hit_step; // For Problem 3 parallel testing
	double *d1_device_dist; // For Problem 3 parallel testing

	HIP_CHECK(hipMalloc(&d1_qx, size));
	HIP_CHECK(hipMalloc(&d1_qy, size));
	HIP_CHECK(hipMalloc(&d1_qz, size));
	HIP_CHECK(hipMalloc(&d1_vx, size));
	HIP_CHECK(hipMalloc(&d1_vy, size));
	HIP_CHECK(hipMalloc(&d1_vz, size));
	HIP_CHECK(hipMalloc(&d1_m, size));
	HIP_CHECK(hipMalloc(&d1_ax, size));
	HIP_CHECK(hipMalloc(&d1_ay, size));
	HIP_CHECK(hipMalloc(&d1_az, size));
	HIP_CHECK(hipMalloc(&d1_is_device, size_int));
	HIP_CHECK(hipMalloc(&d1_hit_step, sizeof(int)));
	HIP_CHECK(hipMalloc(&d1_min_dist, sizeof(double))); // Not used but needed for kernel
	HIP_CHECK(hipMalloc(&d1_missile_hit_step, sizeof(int)));
	HIP_CHECK(hipMalloc(&d1_device_dist, sizeof(double)));
	
	// Cell list arrays for GPU 1
	int *d1_cell_ids = nullptr, *d1_cell_counts = nullptr;
	int *d1_particle_indices = nullptr, *d1_cell_offsets = nullptr;
	CellData *d1_cells = nullptr;
	int *d1_cell_counts_copy = nullptr, *d1_scan_tmp = nullptr;
    int *d1_block_sums = nullptr, *d1_block_prefix = nullptr;
	
	if (n >= 400) {
		const int grid_dim = 20;
		const int num_cells = grid_dim * grid_dim * grid_dim;
		HIP_CHECK(hipMalloc(&d1_cell_ids, n * sizeof(int)));
		HIP_CHECK(hipMalloc(&d1_cell_counts, num_cells * sizeof(int)));
		HIP_CHECK(hipMalloc(&d1_cells, num_cells * sizeof(CellData)));
		HIP_CHECK(hipMalloc(&d1_particle_indices, n * sizeof(int)));
		HIP_CHECK(hipMalloc(&d1_cell_offsets, num_cells * sizeof(int)));
		// Temporary buffers for device-side prefix sum
		HIP_CHECK(hipMalloc(&d1_cell_counts_copy, num_cells * sizeof(int)));
		HIP_CHECK(hipMalloc(&d1_scan_tmp, num_cells * sizeof(int)));

		int threads_scan_local = 256;
		int blocks_scan_local = (num_cells + threads_scan_local - 1) / threads_scan_local;
		HIP_CHECK(hipMalloc(&d1_block_sums, blocks_scan_local * sizeof(int)));
		HIP_CHECK(hipMalloc(&d1_block_prefix, blocks_scan_local * sizeof(int)));
	}

	// Problem 1: Setup without gravity devices (GPU 0)
	for (int i = 0; i < n; i++)
	{
		if (type[i] == "device")
			m[i] = 0;
		is_device[i] = 0;
	}

	HIP_CHECK(hipSetDevice(0));
	HIP_CHECK(hipMemcpy(d0_qx, qx.data(), size, hipMemcpyHostToDevice));
	HIP_CHECK(hipMemcpy(d0_qy, qy.data(), size, hipMemcpyHostToDevice));
	HIP_CHECK(hipMemcpy(d0_qz, qz.data(), size, hipMemcpyHostToDevice));
	HIP_CHECK(hipMemcpy(d0_vx, vx.data(), size, hipMemcpyHostToDevice));
	HIP_CHECK(hipMemcpy(d0_vy, vy.data(), size, hipMemcpyHostToDevice));
	HIP_CHECK(hipMemcpy(d0_vz, vz.data(), size, hipMemcpyHostToDevice));
	HIP_CHECK(hipMemcpy(d0_m, m.data(), size, hipMemcpyHostToDevice));
	HIP_CHECK(hipMemcpy(d0_is_device, is_device.data(), size_int, hipMemcpyHostToDevice));
	
	double init_min = std::numeric_limits<double>::infinity();
	HIP_CHECK(hipMemcpy(d0_min_dist, &init_min, sizeof(double), hipMemcpyHostToDevice));

	// Problem 2: Setup with gravity devices (GPU 1)
	read_input(argv[1], n, planet, asteroid, qx, qy, qz, vx, vy, vz, m, type);
	for (int i = 0; i < n; i++)
	{
		is_device[i] = (type[i] == "device") ? 1 : 0;
	}

	HIP_CHECK(hipSetDevice(1));
	HIP_CHECK(hipMemcpy(d1_qx, qx.data(), size, hipMemcpyHostToDevice));
	HIP_CHECK(hipMemcpy(d1_qy, qy.data(), size, hipMemcpyHostToDevice));
	HIP_CHECK(hipMemcpy(d1_qz, qz.data(), size, hipMemcpyHostToDevice));
	HIP_CHECK(hipMemcpy(d1_vx, vx.data(), size, hipMemcpyHostToDevice));
	HIP_CHECK(hipMemcpy(d1_vy, vy.data(), size, hipMemcpyHostToDevice));
	HIP_CHECK(hipMemcpy(d1_vz, vz.data(), size, hipMemcpyHostToDevice));
	HIP_CHECK(hipMemcpy(d1_m, m.data(), size, hipMemcpyHostToDevice));
	HIP_CHECK(hipMemcpy(d1_is_device, is_device.data(), size_int, hipMemcpyHostToDevice));
	
	int init_hit = param::n_steps + 1;
	HIP_CHECK(hipMemcpy(d1_hit_step, &init_hit, sizeof(int), hipMemcpyHostToDevice));

	// Create streams for each GPU
	hipStream_t stream0, stream1;
	HIP_CHECK(hipSetDevice(0));
	HIP_CHECK(hipStreamCreate(&stream0));
	HIP_CHECK(hipSetDevice(1));
	HIP_CHECK(hipStreamCreate(&stream1));

	double min_dist = std::numeric_limits<double>::infinity();
	int hit_time_step = -2;
	bool gpu1_done = false;

	// Run both simulations in parallel - every step for correctness
	for (int step = 0; step <= param::n_steps; step++)
	{
		// GPU 0: Problem 1
		HIP_CHECK(hipSetDevice(0));
		if (step > 0)
		{
			run_step_gpu(step, n, d0_qx, d0_qy, d0_qz, d0_vx, d0_vy, d0_vz, d0_m, d0_is_device,
									 d0_ax, d0_ay, d0_az, d0_cell_ids, d0_cell_counts, d0_cells,
										d0_particle_indices, d0_cell_offsets, d0_cell_counts_copy, d0_scan_tmp, d0_block_sums, d0_block_prefix, stream0);
		}
		
		// Track minimum distance
		hipLaunchKernelGGL(compute_distance_and_check, dim3(1), dim3(1), 0, stream0,
											 d0_qx, d0_qy, d0_qz, planet, asteroid, d0_min_dist, 0.0, d0_hit_step, step);
		
		// GPU 1: Problem 2 (skip if already found collision)
		if (!gpu1_done)
		{
			HIP_CHECK(hipSetDevice(1));
			if (step > 0)
			{
				run_step_gpu(step, n, d1_qx, d1_qy, d1_qz, d1_vx, d1_vy, d1_vz, d1_m, d1_is_device,
										 d1_ax, d1_ay, d1_az, d1_cell_ids, d1_cell_counts, d1_cells,
											d1_particle_indices, d1_cell_offsets, d1_cell_counts_copy, d1_scan_tmp, d1_block_sums, d1_block_prefix, stream1);
			}
			
			// Check collision
			hipLaunchKernelGGL(compute_distance_and_check, dim3(1), dim3(1), 0, stream1,
												 d1_qx, d1_qy, d1_qz, planet, asteroid, d1_min_dist, param::planet_radius, d1_hit_step, step);
			
			// Periodically check if we found a collision for early termination
			if (step % copy_interval == 0 && step > 0)
			{
				int current_hit;
				HIP_CHECK(hipMemcpyAsync(&current_hit, d1_hit_step, sizeof(int), hipMemcpyDeviceToHost, stream1));
				HIP_CHECK(hipStreamSynchronize(stream1));
				
				if (current_hit <= param::n_steps)
				{
					gpu1_done = true;
				}
			}
		}
	}

	// Final synchronization and result retrieval
	HIP_CHECK(hipSetDevice(0));
	HIP_CHECK(hipStreamSynchronize(stream0));
	HIP_CHECK(hipMemcpy(&min_dist, d0_min_dist, sizeof(double), hipMemcpyDeviceToHost));
	
	HIP_CHECK(hipSetDevice(1));
	HIP_CHECK(hipStreamSynchronize(stream1));
	HIP_CHECK(hipMemcpy(&hit_time_step, d1_hit_step, sizeof(int), hipMemcpyDeviceToHost));
	
	if (hit_time_step > param::n_steps)
	{
		hit_time_step = -2;
	}

	// Problem 3: Find which gravity device to destroy
	int gravity_device_id = -1;
	double missile_cost = 0;

	if (hit_time_step != -2)
	{
		// Find all gravity devices
		std::vector<int> device_indices;
		read_input(argv[1], n, planet, asteroid, qx, qy, qz, vx, vy, vz, m, type);
		for (int i = 0; i < n; i++)
		{
			if (type[i] == "device")
			{
				device_indices.push_back(i);
			}
		}

		int num_devices = device_indices.size();
		double best_cost = std::numeric_limits<double>::infinity();
		
		// Test devices in pairs using both GPUs
		for (int dev_pair = 0; dev_pair < num_devices; dev_pair += 2)
		{
			// Setup device test on GPU 0
			int dev0_idx = device_indices[dev_pair];
			bool gpu0_active = true;
			
			read_input(argv[1], n, planet, asteroid, qx, qy, qz, vx, vy, vz, m, type);
			m[dev0_idx] = 0;
			for (int i = 0; i < n; i++)
				is_device[i] = (type[i] == "device" && i != dev0_idx) ? 1 : 0;
			
			HIP_CHECK(hipSetDevice(0));
			HIP_CHECK(hipMemcpy(d0_qx, qx.data(), size, hipMemcpyHostToDevice));
			HIP_CHECK(hipMemcpy(d0_qy, qy.data(), size, hipMemcpyHostToDevice));
			HIP_CHECK(hipMemcpy(d0_qz, qz.data(), size, hipMemcpyHostToDevice));
			HIP_CHECK(hipMemcpy(d0_vx, vx.data(), size, hipMemcpyHostToDevice));
			HIP_CHECK(hipMemcpy(d0_vy, vy.data(), size, hipMemcpyHostToDevice));
			HIP_CHECK(hipMemcpy(d0_vz, vz.data(), size, hipMemcpyHostToDevice));
			HIP_CHECK(hipMemcpy(d0_m, m.data(), size, hipMemcpyHostToDevice));
			HIP_CHECK(hipMemcpy(d0_is_device, is_device.data(), size_int, hipMemcpyHostToDevice));
			
			int init_val = param::n_steps + 1;
			HIP_CHECK(hipMemcpy(d0_hit_step, &init_val, sizeof(int), hipMemcpyHostToDevice));
			HIP_CHECK(hipMemcpy(d0_missile_hit_step, &init_val, sizeof(int), hipMemcpyHostToDevice));
			
			// Setup device test on GPU 1 (if there's a second device)
			int dev1_idx = -1;
			bool gpu1_active = (dev_pair + 1 < num_devices);
			
			if (gpu1_active)
			{
				dev1_idx = device_indices[dev_pair + 1];
				
				read_input(argv[1], n, planet, asteroid, qx, qy, qz, vx, vy, vz, m, type);
				m[dev1_idx] = 0;
				for (int i = 0; i < n; i++)
					is_device[i] = (type[i] == "device" && i != dev1_idx) ? 1 : 0;
				
				HIP_CHECK(hipSetDevice(1));
				HIP_CHECK(hipMemcpy(d1_qx, qx.data(), size, hipMemcpyHostToDevice));
				HIP_CHECK(hipMemcpy(d1_qy, qy.data(), size, hipMemcpyHostToDevice));
				HIP_CHECK(hipMemcpy(d1_qz, qz.data(), size, hipMemcpyHostToDevice));
				HIP_CHECK(hipMemcpy(d1_vx, vx.data(), size, hipMemcpyHostToDevice));
				HIP_CHECK(hipMemcpy(d1_vy, vy.data(), size, hipMemcpyHostToDevice));
				HIP_CHECK(hipMemcpy(d1_vz, vz.data(), size, hipMemcpyHostToDevice));
				HIP_CHECK(hipMemcpy(d1_m, m.data(), size, hipMemcpyHostToDevice));
				HIP_CHECK(hipMemcpy(d1_is_device, is_device.data(), size_int, hipMemcpyHostToDevice));
				
				HIP_CHECK(hipMemcpy(d1_hit_step, &init_val, sizeof(int), hipMemcpyHostToDevice));
				HIP_CHECK(hipMemcpy(d1_missile_hit_step, &init_val, sizeof(int), hipMemcpyHostToDevice));
			}
			
			// Run simulations in parallel - every step for correctness
			bool collision0 = false, collision1 = false;
			
			for (int step = 0; step <= param::n_steps; step++)
			{
				// GPU 0 simulation (skip if collision already detected)
				if (gpu0_active && !collision0)
				{
					HIP_CHECK(hipSetDevice(0));
					if (step > 0)
					{
						run_step_gpu(step, n, d0_qx, d0_qy, d0_qz, d0_vx, d0_vy, d0_vz, d0_m, d0_is_device,
												 d0_ax, d0_ay, d0_az, d0_cell_ids, d0_cell_counts, d0_cells,
													d0_particle_indices, d0_cell_offsets, d0_cell_counts_copy, d0_scan_tmp, d0_block_sums, d0_block_prefix, stream0);
					}
					
					// Check collision and missile
					hipLaunchKernelGGL(check_collision_and_missile, dim3(1), dim3(1), 0, stream0,
														 d0_qx, d0_qy, d0_qz, planet, asteroid, dev0_idx, d0_min_dist,
														 param::planet_radius, d0_hit_step, d0_missile_hit_step, step);
				}
				
				// GPU 1 simulation (skip if collision already detected)
				if (gpu1_active && !collision1)
				{
					HIP_CHECK(hipSetDevice(1));
					if (step > 0)
					{
						run_step_gpu(step, n, d1_qx, d1_qy, d1_qz, d1_vx, d1_vy, d1_vz, d1_m, d1_is_device,
												 d1_ax, d1_ay, d1_az, d1_cell_ids, d1_cell_counts, d1_cells,
													d1_particle_indices, d1_cell_offsets, d1_cell_counts_copy, d1_scan_tmp, d1_block_sums, d1_block_prefix, stream1);
					}
					
					// Check collision and missile
					hipLaunchKernelGGL(check_collision_and_missile, dim3(1), dim3(1), 0, stream1,
														 d1_qx, d1_qy, d1_qz, planet, asteroid, dev1_idx, d1_min_dist,
														 param::planet_radius, d1_hit_step, d1_missile_hit_step, step);
				}
				
				// Check for early termination periodically
				if (step % copy_interval == 0 && step > 0)
				{
					if (gpu0_active && !collision0)
					{
						HIP_CHECK(hipSetDevice(0));
						int test_collision;
						HIP_CHECK(hipMemcpyAsync(&test_collision, d0_hit_step, sizeof(int), hipMemcpyDeviceToHost, stream0));
						HIP_CHECK(hipStreamSynchronize(stream0));
						if (test_collision <= param::n_steps)
							collision0 = true;
					}
					
					if (gpu1_active && !collision1)
					{
						HIP_CHECK(hipSetDevice(1));
						int test_collision;
						HIP_CHECK(hipMemcpyAsync(&test_collision, d1_hit_step, sizeof(int), hipMemcpyDeviceToHost, stream1));
						HIP_CHECK(hipStreamSynchronize(stream1));
						if (test_collision <= param::n_steps)
							collision1 = true;
					}
					
					// Early exit only if BOTH done (collision means device doesn't work, so we can stop)
					if (collision0 && (!gpu1_active || collision1))
						break;
				}
			}
			
			// Check GPU 0 results
			if (!collision0)
			{
				HIP_CHECK(hipSetDevice(0));
				int missile_hit_step;
				HIP_CHECK(hipMemcpy(&missile_hit_step, d0_missile_hit_step, sizeof(int), hipMemcpyDeviceToHost));
				
				double cost = param::get_missile_cost(missile_hit_step * param::dt);
				if (cost < best_cost)
				{
					best_cost = cost;
					gravity_device_id = dev0_idx;
					missile_cost = cost;
				}
			}
			
			// Check GPU 1 results
			if (gpu1_active && !collision1)
			{
				HIP_CHECK(hipSetDevice(1));
				int missile_hit_step;
				HIP_CHECK(hipMemcpy(&missile_hit_step, d1_missile_hit_step, sizeof(int), hipMemcpyDeviceToHost));
				
				double cost = param::get_missile_cost(missile_hit_step * param::dt);
				if (cost < best_cost)
				{
					best_cost = cost;
					gravity_device_id = dev1_idx;
					missile_cost = cost;
				}
			}
		}
	}

	// Free device memory
	HIP_CHECK(hipSetDevice(0));
	HIP_CHECK(hipFree(d0_qx));
	HIP_CHECK(hipFree(d0_qy));
	HIP_CHECK(hipFree(d0_qz));
	HIP_CHECK(hipFree(d0_vx));
	HIP_CHECK(hipFree(d0_vy));
	HIP_CHECK(hipFree(d0_vz));
	HIP_CHECK(hipFree(d0_m));
	HIP_CHECK(hipFree(d0_ax));
	HIP_CHECK(hipFree(d0_ay));
	HIP_CHECK(hipFree(d0_az));
	HIP_CHECK(hipFree(d0_is_device));
	HIP_CHECK(hipFree(d0_dist));
	HIP_CHECK(hipFree(d0_min_dist));
	HIP_CHECK(hipFree(d0_hit_step));
	HIP_CHECK(hipFree(d0_missile_hit_step));
	HIP_CHECK(hipFree(d0_device_dist));
	if (d0_cell_ids) {
		HIP_CHECK(hipFree(d0_cell_ids));
		HIP_CHECK(hipFree(d0_cell_counts));
		HIP_CHECK(hipFree(d0_cells));
		HIP_CHECK(hipFree(d0_particle_indices));
		HIP_CHECK(hipFree(d0_cell_offsets));
		HIP_CHECK(hipFree(d0_cell_counts_copy));
		HIP_CHECK(hipFree(d0_scan_tmp));
		// Free per-block scan temporaries
		if (d0_block_sums) HIP_CHECK(hipFree(d0_block_sums));
		if (d0_block_prefix) HIP_CHECK(hipFree(d0_block_prefix));
	}
	HIP_CHECK(hipStreamDestroy(stream0));

	HIP_CHECK(hipSetDevice(1));
	HIP_CHECK(hipFree(d1_qx));
	HIP_CHECK(hipFree(d1_qy));
	HIP_CHECK(hipFree(d1_qz));
	HIP_CHECK(hipFree(d1_vx));
	HIP_CHECK(hipFree(d1_vy));
	HIP_CHECK(hipFree(d1_vz));
	HIP_CHECK(hipFree(d1_m));
	HIP_CHECK(hipFree(d1_ax));
	HIP_CHECK(hipFree(d1_ay));
	HIP_CHECK(hipFree(d1_az));
	HIP_CHECK(hipFree(d1_is_device));
	HIP_CHECK(hipFree(d1_hit_step));
	HIP_CHECK(hipFree(d1_min_dist));
	HIP_CHECK(hipFree(d1_missile_hit_step));
	HIP_CHECK(hipFree(d1_device_dist));
	if (d1_cell_ids) {
		HIP_CHECK(hipFree(d1_cell_ids));
		HIP_CHECK(hipFree(d1_cell_counts));
		HIP_CHECK(hipFree(d1_cells));
		HIP_CHECK(hipFree(d1_particle_indices));
		HIP_CHECK(hipFree(d1_cell_offsets));
		HIP_CHECK(hipFree(d1_cell_counts_copy));
		HIP_CHECK(hipFree(d1_scan_tmp));
		// Free per-block scan temporaries
		if (d1_block_sums) HIP_CHECK(hipFree(d1_block_sums));
		if (d1_block_prefix) HIP_CHECK(hipFree(d1_block_prefix));
	}
	HIP_CHECK(hipStreamDestroy(stream1));

	write_output(argv[2], min_dist, hit_time_step, gravity_device_id, missile_cost);
	
	auto end_time = std::chrono::high_resolution_clock::now();
	auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
	fprintf(stderr, "Execution time: %.3f seconds\n", duration.count() / 1000.0);
	
	return 0;
}
