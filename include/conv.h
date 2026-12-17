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
    int canaux_sortie;

    // Paramètres appris
    float *poids;
    float *biais;

    // Données du forward
    const float *entree;
    float *sortie;

    // Données du backward
    float *gradient_poids;
    float *gradient_biais;
    float *gradient_entree;

} ConvLayer;

//initialisation de la couche de convolution
// description de la forme attendue par chaque couche de conv
int conv2d_init(
    ConvLayer *couche,
    int hauteur_entree,
    int largeur_entree,
    int canaux_entree,
    int nombre_filtres,
    int taille_filtre,
    int stride,
    int padding 
);

//valeurs réelles à traiter par la couche de convolution
void conv2d_forward(ConvLayer *couche,float *entree); //pas sûre si c bien ça


void relu (float *x) ;
void application_filtre_convolution (int numero_filtre, int x_sortie, int y_sortie, ConvLayer *couche) ; 


//valeur réelle à passer à la couche précédente pour le calcul du gradient
void conv2d_backward(
    ConvLayer *couche,
    float *gradient_poids,
    float *gradient_biais

); //pas sûre si c bien ça

#endif /* CONV_H */