
#include"load_mnist.h"
#include "train_cnn.h"
#include "conv.h"
#include "max_pooling.h"
#include "dense.h"


// à plus grande échelle 


#define LEARNING_RATE 0.01  //0.005f

//#define EPOCH = 15 --> nombre de fois que l'on va passer sur l'ensemble des 60 000 images 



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

    //test de la couche de convolution
    ConvLayer conv1 ;
    conv2d_init(&conv1, 28, 28, 1,32, 3,1,0);
    conv2d_forward(&conv1, input) ;


    //récupérer le fichier après conv1
    //test


    close_training_files();

    return 0 ;
}