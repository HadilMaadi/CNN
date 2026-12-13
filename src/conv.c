#include <stdio.h>
#include "conv.h"

//initialisation de la couche de convolution
int conv2d_init( 
    ConvLayer *couche,
    int hauteur_entree,
    int largeur_entree,
    int canaux_entree,
    int nombre_filtres,
    int taille_filtre,
    int stride,
    int padding
){
    couche -> hauteur_entree = hauteur_entree ; 
    couche -> largeur_entree = largeur_entree ; 
    couche -> canaux_entree = canaux_entree ; 
    couche -> nombre_filtres = nombre_filtres ;
    couche -> taille_filtre = taille_filtre ; 
    couche -> stride = stride ; 
    couche -> padding = padding ;


    //allocation de la mémoire pour les poids et les biais
    couche -> poids = (float *)malloc(nombre_filtres * canaux_entree * taille_filtre * taille_filtre * sizeof(float));
    couche -> biais = (float *)malloc(nombre_filtres * sizeof(float));
    // Calcul de la hauteur et de la largeur de sortie

    return 0 ;
} 
//1er convolution
// conv2d_init(&conv1 , 28, 28 , 1 , 32 , 3 , 1 , 0) ;
//2ème convolution
//conv2d_init (&conv2 , 13 , 13 , 32 , 64 , 3 , 1 , 0);

//initialisation des deux couches de convolution
//0 remplit les dimensions et les autres valeurs pour éviter les valeurs aléatoires dans la structure
ConvLayer conv1 = {0} ; 
ConvLayer conv2 = {0} ;


conv2d_init(&conv1,28,28,1,32,3,1,0);
conv2d_init(&conv2,13,13,32,64,3,1,0);


//etape convolution générale (conv1 et conv2)
void conv2d_forward(
    ConvLayer *couche,
    const float *entree
){
    //gestion des indexs
    //index des tableaux de convolution
    //index des filtres
    int f;
    //index des canaux
    int c;
    //index des pixels du filtre
    int ky;
    int kx;

    size_t index_conv = (((size_t)f* couche -> canaux_entree + c)* couche -> taille_filtre + ky) * couche -> taille_filtre + kx  ; 
    float poids = couche -> poids[index_conv] ;




    //boucle pour faire la convolution sur chaque n  filtre 3x3




    //retourne la sortie de la couche de convolution
    //calcul de la taille de sortie de convolution
    couche -> hauteur_sortie = ((couche -> hauteur_entree + 2 * couche -> padding - couche -> taille_filtre ) / couche -> stride ) + 1 ; 
    couche -> largeur_sortie = ((couche -> largeur_entree + 2 * couche -> padding - couche -> taille_filtre ) / couche -> stride ) + 1 ; 
    couche -> canaux_sortie = couche -> nombre_filtres;
    
    //allocation de la mémoire pour la sortie de la couche
    couche -> sortie = (float *)malloc(couche -> hauteur_sortie * couche -> largeur_sortie * couche -> canaux_sortie * sizeof(float));


}


//après
void conv2d_backward(
    ConvLayer *couche,
    const float *gradient_sortie){



    }