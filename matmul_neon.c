#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <math.h>

#include <arm_neon.h>

#define N 100
#define LOOP_COUNT_INT 100
#define LOOP_COUNT_DOUBLE 100

#define PI 3.1415926535
#define DEG_TO_RAD (PI / 180.0)

void fill_int(uint32_t m[N][N]) {
	for(int i = 0; i < N; i++) {
		for(int j = 0; j < N; j++) {
			m[i][j] = rand() % 101;
		}
	}
}

void matmul_int(uint32_t A[N][N], uint32_t B[N][N], uint32_t C[N][N]) {
	for(int i = 0; i < N; i++) {
		for(int j = 0; j < N; j++) {
			C[i][j] = 0;
		}
	}

	for(int i = 0; i < N; i++) {
		for(int k = 0; k < N; k++) {
			uint32_t a = A[i][k];
			for(int j = 0; j < N; j++) {
				C[i][j] += a * B[k][j];
			}
		}
	}
}

static void matmul_int_neon(uint32_t A[N][N], uint32_t B[N][N], uint32_t C[N][N])
{
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            C[i][j] = 0;

    for (int i = 0; i < N; i++) {
        uint32_t *c = C[i];
        for (int k = 0; k < N; k++) {
            uint32_t a = A[i][k];
            const uint32_t *b = B[k];
            int j = 0;

            for (; j + 16 <= N; j += 16) {
                uint32x4_t c0 = vld1q_u32(c + j);
                uint32x4_t c1 = vld1q_u32(c + j + 4);
                uint32x4_t c2 = vld1q_u32(c + j + 8);
                uint32x4_t c3 = vld1q_u32(c + j + 12);

                c0 = vmlaq_n_u32(c0, vld1q_u32(b + j),      a);
                c1 = vmlaq_n_u32(c1, vld1q_u32(b + j + 4),  a);
                c2 = vmlaq_n_u32(c2, vld1q_u32(b + j + 8),  a);
                c3 = vmlaq_n_u32(c3, vld1q_u32(b + j + 12), a);

                vst1q_u32(c + j,      c0);
                vst1q_u32(c + j + 4,  c1);
                vst1q_u32(c + j + 8,  c2);
                vst1q_u32(c + j + 12, c3);
            }
            for (; j + 4 <= N; j += 4)
                vst1q_u32(c + j, vmlaq_n_u32(vld1q_u32(c + j), vld1q_u32(b + j), a));
        }
    }
}

void fill_float(float m[N][N]) {
	for(int i = 0; i < N; i++) {
		for(int j = 0; j < N; j++) {
			int deg = i * N + j;
			m[i][j] = sin((deg % 360) * DEG_TO_RAD);
		}
	}
}

static void matmul_float_neon(float A[N][N], float B[N][N], float C[N][N])
{
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            C[i][j] = 0.0f;

    for (int i = 0; i < N; i++) {
        float *c = C[i];
        for (int k = 0; k < N; k++) {
            float32x4_t a = vdupq_n_f32(A[i][k]);
            const float *b = B[k];
            int j = 0;
            for (; j + 8 <= N; j += 8) {
                float32x4_t c0 = vld1q_f32(c + j);
                float32x4_t c1 = vld1q_f32(c + j + 4);
                c0 = vfmaq_f32(c0, a, vld1q_f32(b + j));
                c1 = vfmaq_f32(c1, a, vld1q_f32(b + j + 4));
                vst1q_f32(c + j,     c0);
                vst1q_f32(c + j + 4, c1);
            }
            for (; j + 4 <= N; j += 4)
                vst1q_f32(c + j, vfmaq_f32(vld1q_f32(c + j), a, vld1q_f32(b + j)));
            for (; j < N; j++)
                c[j] += A[i][k] * b[j];
        }
    }
}

void matmul_double(double A[N][N], double B[N][N], double C[N][N]) {
	for(int i = 0; i < N; i++) {
		for(int j = 0; j < N; j++) {
			C[i][j] = 0;
		}
	}

	for(int i = 0; i < N; i++) {
		for(int k = 0; k < N; k++) {
			double a = A[i][k];
			for(int j = 0; j < N; j++) {
				C[i][j] += a * B[k][j];
			}
		}
	}
}

int main() {
	static uint32_t A[N][N], B[N][N], C[N][N];

	srand(1);
	fill_int(A);
	fill_int(B);

	clock_t start_int = clock();
	for(int i = 0; i < LOOP_COUNT_INT; i++) {
		matmul_int_neon(A, B, C);
	}
	clock_t end_int = clock();

	printf("Number of int matmul repetitions: %d\n", LOOP_COUNT_INT);
	printf("Int matmul time: %.3f ms\n", 1000.0 * (end_int - start_int) / CLOCKS_PER_SEC);

	static float Ad[N][N], Bd[N][N], Cd[N][N];

	fill_float(Ad);
	fill_float(Bd);

	clock_t start_float = clock();
	for(int i = 0; i < LOOP_COUNT_DOUBLE; i++) {
		matmul_float_neon(Ad, Bd, Cd);
	}
	clock_t end_float = clock();

	printf("Number of float matmul repetitions: %d\n", LOOP_COUNT_DOUBLE);
	printf("Float matmul time: %.3f ms\n", 1000.0 * (end_float - start_float) / CLOCKS_PER_SEC);

	return 0;
}
