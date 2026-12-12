#include <stdio.h>
#include "relu.h"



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