#ifndef DENSE_H
#define DENSE_H

typedef enum {
    NONE = 0,      // Aucune activation
    RELU = 1,     // Pour les couches cachées (ex: dense1)
    SOFTMAX = 2  // Pour la couche de sortie (ex: dense2)

}ActivationCalcul;

typedef struct {

    int taille_entree;
    int nombre_neurone;
    ActivationCalcul type_calcul ; 

    float *entree;

    float *poids;
    float *biais;
    float *neurone_sortie;


}DenseLayer;

//initialisation de la couche dense
void dense_init(DenseLayer *couche, int taille_entree, int nombre_neurone, ActivationCalcul type_calcul) ; 

// couche dense du réseau de neurones
void dense_forward(DenseLayer *couche, float *entree) ;

void dense_relu( float *x ) ; 

void softmax(DenseLayer *couche);


void dense_backward();



#endif /* DENSE_H */