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
void conv2D_forward(int n, int noyau_conv,unsigned int image_entree,int hauteur, int poids, int biais);

void conv2D_backward(int n, int noyau_conv,unsigned int image_entree,int hauteur, int poids, int biais) ;








#endif /* CONV_H */