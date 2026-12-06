//définir les couches du réseau de neurones 
//ici on va définir Conv2D, RELU, MaxPooling, Flatten, Dense 
#ifndef __COUCHE_CNN_H
#define __COUCHE_CNN_H



//définir les structures des données d'entrée et de sortie pour chaque couche






//lecture et stockage de l'image MNIST dans un tableau 2D de taille 28x28
void lecture_mnist(){}

// création de n filtre de convolution à tester sur l'image d'entrée 
void convolution_layer(int n, int W,unsigned int X,int h, int w, int b){}

// fonction d'activation ReLU (Rectified Linear Unit)
void relu (int x){}

//reduction de dimension 
void max_pooling(int h, int w, int b){}

// aplatissage tableau 2D en tableau 1D
void flatten (){
}

// couche dense du réseau de neurones
void dense_layer(){}

#endif /* __COUCHE_CNN_H*/