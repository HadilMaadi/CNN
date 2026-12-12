// Convolutional Neural Network (CNN)
#include <stdio.h>
#include "cnn.h"




//lecture et stockage de l'image MNIST dans un tableau 2D de taille 28x28
void lecture_mnist(){
//utilité je sais pas

}


// création de n filtre de convolution à tester sur l'image d'entrée 
void conv2D_forward(int n, int noyau_conv,unsigned int image_entree,int hauteur, int poids, int biais){

}

// fonction d'activation ReLU (Rectified Linear Unit)
float reLU_forward(float x){
    if (x < 0.0f){
        x = 0.0f;
    }
    return x;
}

float reLU_backward(float x){
    if (x < 0.0f){
        x = 0.0f;
    }
    return x;
}



//reduction de dimension 
void max_pooling(int h, int w, int b){
    
}


// aplatissage tableau 2D en tableau 1D
void flatten (){
}

// couche dense du réseau de neurones
float dense_layer(){

    float flat[1600];

}


// etape d'apprentissage du réseau de
void apprentissage (){

}

//étape de test des 10 000 images du dataset MNIST restantes
void test (){
    
}


int main (){


    return 0;
}