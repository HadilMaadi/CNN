#ifndef CNN_H
#define CNN_H

#include <stdlib.h>


// Architecture du CNN
#define INPUT_SIZE 784 //dimension de l'image MNIST (28x28)
#define NUM_CLASSES 10 //nombre de classes


//nb de filtres de convolution par couche
#define CONV1_FILTERS 32 
#define CONV2_FILTERS 64 


//indice pour accéder à un pixel de l'image MNIST ?? à retirer ?
#define INDEX(ligne, colonne) ((ligne) * LARGEUR_IMAGE + (colonne)) ; 



//structure des paramètres du CNN
typedef struct{

    // Poids et biais de convolution
    float *conv1_weights;
    float *conv1_biases;

    float *conv2_weights;
    float *conv2_biases;

    // Poids et biais des couches denses
    float *dense1_weights;
    float *dense1_biases;

    float *dense2_weights;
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