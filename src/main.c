
#include "load_mnist.h"
#include "train_cnn.h"
#include "conv.h"
#include "max_pooling.h"
#include "dense.h"

// à plus grande échelle 
// (Note : quand tu passeras ensuite à l'apprentissage complet sur les 60 000 images, il te suffira d'allouer un grand tableau image *dataset = malloc(60000 * sizeof(image)); et de mettre read_training_image(i, &dataset[i]); dans une boucle for entre open_training_files() et close_training_files()


#define LEARNING_RATE 0.01 ; //0.005f

//epoch = 15 --> nombre de fois que l'on va passer sur l'ensemble des 60 000 images 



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

    close_training_files();

    return 0 ;
}