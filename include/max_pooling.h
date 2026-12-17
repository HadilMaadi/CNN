#ifndef MAX_POOLING_H
#define MAX_POOLING_H

typedef struct {

    float *entree;
    float *sortie; 

    // paramètres d'entrée
    int hauteur_entree ; 
    int largeur_entree ;
    int canaux_entree ;

    // paramètre de sortie
    int hauteur_sortie ; 
    int largeur_sortie ; 
    int canaux_sortie ; 

    int stride; 

    //retropopagation
    float *erreur_recue ; 

}MaxPoolingLayer;

void init_max_pooling(int hauteur_entree, int largeur_entree, int canaux_entree, int stride, MaxPoolingLayer *couche);

void maxpooling_forward( MaxPoolingLayer *couche,float *entree ); //peut-être faire passer le gradient en paramètre

void maxpooling_backward(MaxPoolingLayer *couche, float *tableau_erreur_d1); //peut-être faire passer le gradient en paramètre

//reduction de dimension 
// retourne ( step 1 : 13x13x32 ensuite 5 x 5 x 64)
// garde le max de chaque bloc de 2x2 pixels



#endif /* MAX_POOLING_H */