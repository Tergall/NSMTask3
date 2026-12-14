#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <math.h>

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

void fill_float(float m[N][N]) {
	for(int i = 0; i < N; i++) {
		for(int j = 0; j < N; j++) {
			int deg = i * N + j;
			m[i][j] = sin((deg % 360) * DEG_TO_RAD);
		}
	}
}

void matmul_float(float A[N][N], float B[N][N], float C[N][N]) {
	for(int i = 0; i < N; i++) {
		for(int j = 0; j < N; j++) {
			C[i][j] = 0;
		}
	}

	for(int i = 0; i < N; i++) {
		for(int k = 0; k < N; k++) {
			float a = A[i][k];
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
		matmul_int(A, B, C);
	}
	clock_t end_int = clock();

	printf("Number of int matmul repetitions: %d\n", LOOP_COUNT_INT);
	printf("Int matmul time: %.3f ms\n", 1000.0 * (end_int - start_int) / CLOCKS_PER_SEC);

	static float Ad[N][N], Bd[N][N], Cd[N][N];

	fill_float(Ad);
	fill_float(Bd);

	clock_t start_float = clock();
	for(int i = 0; i < LOOP_COUNT_DOUBLE; i++) {
		matmul_float(Ad, Bd, Cd);
	}
	clock_t end_float = clock();

	printf("Number of float matmul repetitions: %d\n", LOOP_COUNT_DOUBLE);
	printf("Float matmul time: %.3f ms\n", 1000.0 * (end_float - start_float) / CLOCKS_PER_SEC);

	return 0;
}
