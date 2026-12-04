#include <math.h> 
#include <stdlib.h> 
#include <stdio.h>
#include <sys/time.h>
#include <string.h>
#include <curand_kernel.h> //para generar caracteres aleatorios en CUDA

#define N 100
#define hilos 100

double cpuTime(){
	struct timeval tp;
	gettimeofday(&tp, NULL);
	return ((double) tp.tv_sec + (double)tp.tv_usec*1.e-06);
}


__global__ void conteoGPU(char *str, char c, int *conteo, int trozo, size_t lenStr){
	int idx = threadIdx.x + (blockDim.x * blockIdx.x);
	int segmento = trozo * idx;
	if (segmento > lenStr) return;
	
	int contador = 0;
	for (int i = 0; i < trozo && (segmento + i) < lenStr; i++){

		if(str[segmento + i] == c) contador++; 
	}
	conteo[idx] = contador;
	
}


void conteoCPU(char *str, char c, size_t *conteo, size_t lenStr){
	size_t contador = 0;
	for (int i = 0; i < lenStr; i++){
		if(str[i] == c) contador++;
	}
	*conteo = contador;
	
}

void mostrarArr(int *A, size_t lenA){
	printf("[");
	for (int i = 0; i < lenA; i++){
		printf("%d ", A[i]);
	}
	printf("]\n");
}

int reduceSerial(int *A, int size){
	int contador = 0;
	for(int i = 0; i < size; i++){
		contador += A[i];
	}

	return contador;
	
}

__global__ void initialStrGPU (char *A, int n, unsigned long semilla){
	int idx = blockIdx.x * blockDim.x + threadIdx.x;

	if (idx < n) {
		// crea un estado local para este hilo.
		curandState state;

		// inicializar el generador (semilla, secuencia, offset = 0, &state)
		curand_init(semilla, idx, 0, &state);

		// generar un número aleatorio y convertirlo a letra ('a' - 'z')
		unsigned int num_aleatorio = curand(&state);
		A[idx] = 'a' + (num_aleatorio % 26);
	}
}


int main (){
	
	//Variables para medir el tiempo sobre el CPU.
	double tic, toc, tictocStr, tictocC, tictocG = 0;
	int hilos_columna = 128;

	/*
		Inicializar el str utilizando GPUs.
	*/
	
	// 1. Reservamos espacio en CPU.
	size_t nBytes = N * sizeof(char);
	char *h_str;

	h_str = (char*) malloc(nBytes);
	
	// 2. Reservamos espacio en GPU.
	char *d_str;
	
	cudaMalloc((void**) &d_str, nBytes);

	// 3. Lanzamos kernel.
	dim3 block(hilos_columna);
	dim3 grid((N + hilos_columna - 1)/ hilos_columna);
	tic = cpuTime();
	initialStrGPU<<<grid, block>>>(d_str, N, time(NULL));
	toc = cpuTime();
	tictocStr = toc - tic;
	
	cudaMemcpy(h_str, d_str, nBytes, cudaMemcpyDeviceToHost);
	h_str[N] = '\0';
	
	printf("=============================================\n");
	printf("Cadena generada en GPU: %s\n", h_str);
	printf("El tamaño de la cadena es de: %d\n", N);
	printf("---------------------------------------------\n");


	/*
		Conteo de caracter especifico en GPU y CPU.
	*/ 

	// 1. Reservamos espacio en CPU e inicializamos.
	char c = 'a';
	size_t contador = 0;

	//2. Reservamos espacio para la GPU.



	

	cudaFree(d_str);
	free(h_str);
	return 0;
	


}
