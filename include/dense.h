#ifndef DENSE_H
#define DENSE_H


typedef struct {
        // Configuration
    int hauteur_entree; //ex : 28
    int largeur_entree; //ex : 28
    int canaux_entree; //ex: 1 

    int hauteur_sortie; //calculé avec une fonction
    int largeur_sortie; //calculé avec une fonction ?

    // Paramètres appris
    float *poids;
    float *biais;

    // Données du forward
    float *entree;
    float *sortie;

    // Données du backward
    float *gradient_poids;
    float *gradient_biais;
    float *gradient_entree;



} DenseLayer;



// couche dense du réseau de neurones
float dense_layer() ;






#endif /* DENSE_H */