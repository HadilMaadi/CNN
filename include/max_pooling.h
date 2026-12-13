#ifndef MAX_POOLING_H
#define MAX_POOLING_H



typedef struct {
    int hauteur_entree; //ex : 28
    int largeur_entree; //ex : 28
    int canaux_entree; //ex: 1 

    int hauteur_sortie; //calculé avec une fonction
    int largeur_sortie; //calculé avec une fonction ?

    float *entree;
    float *sortie;

    float *gradient_entree; // ? on ne calcule pas le gradient ici ?

    int *indices_max; // pour créer un nv tableau de gradient_entree avec les indices des max de chaque bloc de 2x2 pixels
}MaxPoolingLayer ;



float maxpooling_layer_forward(MaxPoolingLayer *layer ); //peut-être faire passer le gradient en paramètre

float maxpooling_layer_backward(MaxPoolingLayer *layer); //peut-être faire passer le gradient en paramètre

//reduction de dimension 
// retourne ( step 1 : 13x13x32 ensuite 5 x 5 x 64)
// garde le max de chaque bloc de 2x2 pixels



#endif /* MAX_POOLING_H */