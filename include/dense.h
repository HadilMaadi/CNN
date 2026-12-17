#ifndef DENSE_H
#define DENSE_H

typedef struct {

    int taille_entree;
    int nombre_neurone;

    float *entree;

    float *poids;
    float *biais;
    float *neurone_sortie;

    //gradients pour la retropropagation
    float *erreur_recue;

}DenseLayer;

//initialisation de la couche dense
void dense_init(DenseLayer *couche, int taille_entree, int nombre_neurone) ; 

// couche dense du réseau de neurones
void dense1_forward(DenseLayer *couche, float *entree) ;

void dense2_forward(DenseLayer *couche, float *entree);

void dense_relu( float *x ) ; 

void softmax(DenseLayer *couche);


// retropopagation
void dense1_backward(DenseLayer *couche, float *tableau_erreur_d2, float taux_apprentissage);

void dense2_backward(DenseLayer *couche, int bonne_reponse , float taux_apprentissage );

#endif /* DENSE_H */