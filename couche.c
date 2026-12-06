#include<stdio.h>
#include "couche.h"







//fonction d'activation ReLU (Rectified Linear Unit)
void relu (int x){
    if (x < 0){
        x = 0;
    }
    return x;
}