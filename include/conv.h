#ifndef CONV_H
#define CONV_H


//dimension de l'image MNIST
#define LARGEUR_IMAGE 28
#define HAUTEUR_IMAGE 28

//dimension du filtre de convolution
#define FILTER_SIZE 3

//indice pour accéder à un pixel de l'image MNIST
#define INDEX(ligne, colonne) ((ligne) * LARGEUR_IMAGE + (colonne)) ; 

// création de n filtre de convolution à tester sur l'image d'entrée 
void conv2D_forward(
    const float *input, // image d'entrée (taille : input_h x input_w x input_channels)
    float *output, // image de sortie (taille : output_h x output_w x output_channels)
    const float *weights, // poids du filtre de convolution
    const float *biases, // biais du filtre de convolution
    int input_h, // hauteur de l'image d'entrée
    int input_w, // largeur de l'image d'entrée
    int input_channels, // nombre de canaux de l'image d'entrée
    int output_channels, // nombre de canaux de l'image de sortie
    int kernel_size ); // taille du filtre de convolution (3x3)

void conv2D_backward(
     const float *input,
    const float *weights,
    const float *grad_output, // gradients de l'image de sortie
    float *grad_input, // gradients de l'image d'entrée
    float *grad_weights, // gradients des poids
    float *grad_biases, // gradients des biais
    int input_h, //hauteur de l'image d'entrée
    int input_w,//largeur de l'image d'entrée
    int input_channels, //nb canaux de l'image d'entrée
    int output_channels, //nb canaux de l'image de sortie
    int kernel_size //taille du filtre 
);




#endif /* CONV_H */