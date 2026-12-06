// Convolutional Neural Network (CNN)
#include <stdio.h>
#include "cnn.h"




//lecture et stockage de l'image MNIST dans un tableau 2D de taille 28x28
void lecture_mnist(){


}


// création de n filtre de convolution à tester sur l'image d'entrée 
void convolution_layer(int n, int W,unsigned int X,int h, int w, int b){
    

}

// fonction d'activation ReLU (Rectified Linear Unit)
void relu (int x){
    if (x < 0){
        x = 0;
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
void dense_layer(){

    int flat[1600];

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