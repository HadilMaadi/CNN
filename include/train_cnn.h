#ifndef CNN_H
#define CNN_H

#include <stdlib.h>

//paramètre du réseau de neurones convolutionnel
typedef struct{

    // Poids et biais de convolution
    float *conv1_poids;
    float *conv1_biases;

    float *conv2_poids;
    float *conv2_biases;

    // Poids et biais des couches denses
    float *dense1_poids;
    float *dense1_biases;

    float *dense2_poids;
    float *dense2_biases;

    // Activations intermédiaires
    float *conv1_output;
    float *pool1_output;

    float *conv2_output;
    float *pool2_output;

    float *flatten_output;
    float *dense1_output;
    float *output;

   
}CNN ;


// Initialisation du réseau
int cnn_init(CNN *cnn);

// Libération de la mémoire
void cnn_free(CNN *cnn);

// Propagation avant
void cnn_forward(
    CNN *cnn,
    const float *input
);

// Rétropropagation
void cnn_backward(
    CNN *cnn,
    const float *input,
    int label
);


#endif /* CNN_H */