
#include "load_mnist.h"
#include "cnn.h"




int main(){
    image img ; 
    float input[28*28] ; 


    open_training_files() ;
    //lire la 1ere image d'indice 0 ou indice aléatoire ?
    read_training_image(0, &img) ; 

    //normaliser l'image pour traitement
    for (int i = 0 ; i < 28*28 ; i++){
        //transformer les valeurs de 0 à 255 en valeurs dans [0,1]
        // ASCII en float
        input[i] = (float)img.imgbuf[i] / 255.0f ; 
    }
}