#ifndef DENSE_H
#define DENSE_H


typedef struct {

    int taille_entree;
    int nombre_neurone;

    float *entree;

    float *poids;
    float *biais;
    float *neurone_sortie;


}DenseLayer;

//initialisation de la couche dense
void dense_init(DenseLayer *couche, int taille_entree, int nombre_neurone) ; 

// couche dense du réseau de neurones
void dense_layer(DenseLayer *couche, float *entree) ;


#endif /* DENSE_H */