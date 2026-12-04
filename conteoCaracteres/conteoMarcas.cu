#include <math.h> 
#include <stdlib.h> 
#include <stdio.h>
#include <sys/time.h>
#include <string.h>
#include <curand_kernel.h> //para generar caracteres aleatorios en CUDA

#define N 90000000
#define HILOS_POR_BLOQUE 256
#define BLOQUES 256
#define TOTAL_HILOS (BLOQUES * HILOS_POR_BLOQUE)
#define TROZO ((N + TOTAL_HILOS -1) / TOTAL_HILOS)

double cpuTime(){
	struct timeval tp;
	gettimeofday(&tp, NULL);
	return ((double) tp.tv_sec + (double)tp.tv_usec*1.e-06);
}


// version grid-stride (coalescing)
__global__ void conteoGPU_coalescing(){

}












// version bloques-contiguos
__global__ void conteoGPU(char *str, char c, int *conteo, int trozo, size_t lenStr){
	int idx = threadIdx.x + (blockDim.x * blockIdx.x);
	int segmento = trozo * idx;
	if (segmento >= lenStr) return;
	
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

size_t reduceSerial(int *A, int size){
	size_t contador = 0;
	for(int i = 0; i < size; i++){
		contador += A[i];
	}

	return contador;
	
}

void inicializarArr(int *A, int size){
  for(int i = 0; i < size; i++){
    A[i] = 0;
  }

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
	
	h_str = (char*) malloc(nBytes + 1);
	
	// 2. Reservamos espacio en GPU.
	char *d_str;
	
	cudaMalloc((void**) &d_str, nBytes);

	// 3. Lanzamos kernel.
	dim3 block(hilos_columna);
	dim3 grid((N + hilos_columna - 1)/ hilos_columna);
	tic = cpuTime();
	initialStrGPU<<<grid, block>>>(d_str, N, time(NULL));
  cudaDeviceSynchronize();
	toc = cpuTime();
	tictocStr = toc - tic;
	
	cudaMemcpy(h_str, d_str, nBytes, cudaMemcpyDeviceToHost);
	h_str[N] = '\0';
	
	printf("=============================================\n");
	printf("Cadena generada en GPU: %.12s... \n", h_str);
	printf("El tamaño de la cadena es de: %d\n", N);
	printf("Tiempo de procesamiento para generar la cadena: %f\n", tictocStr);
	printf("=============================================\n");


	/*
		Conteo de caracter especifico en GPU y CPU.
	*/ 
	
	dim3 block2(HILOS_POR_BLOQUE);
	dim3 grid2(BLOQUES);
	

	// 1. Reservamos espacio en CPU e inicializamos.
	char c = 'a';
	size_t contador = 0;
	int *h_conteo;
	nBytes = TOTAL_HILOS * sizeof(int);
	
	h_conteo = (int*) malloc(nBytes);
  inicializarArr(h_conteo, TOTAL_HILOS);

	// 2. Reservamos espacio para la GPU.
	int *d_conteo;
	cudaMalloc((void**) &d_conteo, nBytes);
	
	// 3. Transferimos la informacion faltante a la GPU.
	cudaMemcpy(d_conteo, h_conteo, nBytes, cudaMemcpyHostToDevice);

	// 4.1 Lanzamos version serial
	tic = cpuTime();
	conteoCPU(h_str, c, &contador, N);
	toc = cpuTime();
	tictocC = toc - tic;

	// 4.2 Lanzamos el kernel
	tic = cpuTime();
	conteoGPU<<<grid2, block2>>>(d_str, c, d_conteo, TROZO , N);
	cudaDeviceSynchronize();
	toc = cpuTime();
	tictocG = toc - tic;

	// 5. Traer resultados de la GPU e imprimir informe del programa.

	cudaMemcpy(h_conteo, d_conteo, nBytes, cudaMemcpyDeviceToHost);
	size_t contadorGPU = reduceSerial(h_conteo, TOTAL_HILOS);

	printf("\n----------- CPU ----------\n");
	printf("Tiempo de ejecucion: %f\n", tictocC);
	printf("Caracter objetivo: %c\n", c);
	printf("Contador resultante: %zu\n", contador); 

	printf("\n----------- GPU ----------\n");
  printf("Cantidad total de Hilos: %d\n", TOTAL_HILOS);
	printf("Tiempo de ejecucion: %f\n", tictocG);
	printf("Caracter objetivo: %c\n", c);
	printf("Contador resultante: %zu\n", contadorGPU);
	printf("Speedup GPU vs CPU: %f\n", (tictocC/tictocG));


	
	//printf("\n----------- CPU (Coalesing) ----------\n");


	// 6. Liberamos memoria.
	cudaFree(d_str);
	cudaFree(d_conteo);
	free(h_str);
	free(h_conteo);
	return 0;
	


}
