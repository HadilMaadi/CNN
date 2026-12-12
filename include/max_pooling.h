#ifndef MAX_POOLING_H
#define MAX_POOLING_H



//reduction de dimension 
// retourne ( step 1 : 13x13x32 ensuite 5 x 5 x 64)
// garde le max de chaque bloc de 2x2 pixels
void maxpooling_layer_forward(int h, int w, int b);

void maxpooling_layer_backward(int h, int w, int b) ; //peut-être faire passer le gradient en paramètre





#endif /* MAX_POOLING_H */