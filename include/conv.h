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

void conv_layer_forward(ConvLayer *layer, const float *input); //pas sûre si c bien ça
void conv_layer_backward(ConvLayer *layer, const float *input, const float *gradient_poids); //pas sûre si c bien ça

#endif /* CONV_H */