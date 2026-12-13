#ifndef CONV_H
#define CONV_H

//taper l'index d'un pixel dans le tableau 1D de l'image MNIST
#define INDEX(ligne, colonne) ((ligne) * LARGEUR_IMAGE + (colonne))


// création de n filtre de convolution à tester sur l'image d'entrée 
typedef struct {

    // Configuration
    int hauteur_entree; //ex : 28
    int largeur_entree; //ex : 28
    int canaux_entree; //ex: 1 

    int nombre_filtres; //n nombre de filtre de convolution à tester sur l'image d'entrée
    int taille_filtre; //kernel
    int stride; 
    int padding;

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

} ConvLayer;

void conv2d_forward(
    ConvLayer *couche,
    float *entree,
    int hauteur_entree,
    int largeur_entree,
    int canaux_entree,
    int nombre_filtres, 
    int stride,
    int padding

); //pas sûre si c bien ça



void conv2d_backward(
    ConvLayer *couche,
    const float *gradient_poids,
    const float *gradient_biais,
    const float *gradient_entree, 
    float *sortie

); //pas sûre si c bien ça

#endif /* CONV_H */