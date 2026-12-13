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


    //fallback si erreur de paramètres
    if (!couche || stride <= 0 || taille_filtre <= 0) return -1;

    //calcul des dimensions de sortie de la couche de convolution
    couche -> hauteur_sortie = ((couche -> hauteur_entree + 2 * couche -> padding - couche -> taille_filtre ) / couche -> stride ) + 1 ; 
    couche -> largeur_sortie = ((couche -> largeur_entree + 2 * couche -> padding - couche -> taille_filtre ) / couche -> stride ) + 1 ; 
    couche -> canaux_sortie = couche -> nombre_filtres;

    //calcul des la taille des tableaux de poids, biais, entree et sortie
    size_t nb_poids = (size_t)nombre_filtres * canaux_entree * taille_filtre * taille_filtre ; 
    size_t nb_biais = (size_t)nombre_filtres;
    size_t nb_entree = (size_t)hauteur_entree * largeur_entree * canaux_entree;
    //ici on précise les pointeurs de sortie car les valeurs sont pas encore calculées
    size_t nb_sortie = (size_t)couche -> hauteur_sortie * couche -> largeur_sortie * couche -> canaux_sortie;

    //allocation mémoire des poids, biais et sortie 
    couche->poids = (float *)malloc(nb_poids * sizeof(float));
    couche->biais = (float *)calloc(nb_biais, sizeof(float));
    couche->sortie = (float *)malloc(nb_sortie * sizeof(float));


    //allocation mémoire des gradients --> rétropropagation




    return 0 ;
} 

//etape convolution générale (conv1 et conv2)
void conv2d_forward(
    ConvLayer *couche,
    const float *entree
){
    
    //allocation de la mémoire pour la sortie de la couche
    couche -> sortie = (float *)malloc(couche -> hauteur_sortie * couche -> largeur_sortie * couche -> canaux_sortie * sizeof(float));


}


//après
void conv2d_backward(
    ConvLayer *couche,
    const float *gradient_sortie){



    }