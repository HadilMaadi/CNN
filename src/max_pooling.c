#include <stdio.h>
#include "max_pooling.h"



float maxpooling_layer_forward(int h, int w, int b){
    
    //reduction de dimension 
    // retourne ( step 1 : 13x13x32 ensuite 5 x 5 x 64)
    // garde le max de chaque bloc de 2x2 pixels

}


float maxpooling_layer_backward(int h, int w, int b){
    
    //reduction de dimension 
    //on renvoit le gradient de la couche maxpooling vers la couche précédente
    // retourne ( step 1 : 13x13x32 ensuite 5 x 5 x 64)
    // garde le max de chaque bloc de 2x2 pixels

}