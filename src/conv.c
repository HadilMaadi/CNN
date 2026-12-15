#include <stdio.h>
#include "conv.h"
#include "load_mnist.h"
#include <math.h>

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
    //masque de convolution vertical et horizontal (Sobel)
    int Sh[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
    int Sv[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};


    //à changer avec alloc
    float dst_h[couche -> hauteur_sortie * couche -> largeur_sortie * couche -> canaux_sortie];
    float dst_v[couche -> hauteur_sortie * couche -> largeur_sortie * couche -> canaux_sortie];


    //allocation de la mémoire couche -> entree = entree;pour la sortie de la couche
    //26x26x32 = 21632
    //création d'un tableau de taille 26x26x32
    couche -> entree = entree; //on dit bien que l'entrée de la couche --> dans la couche ConvLayer

    //application des filtres de convolution sur l'image d'entrée 
    //for --> index début 0 jusqu'à 28x28x1


    //masque horizontal
    for (int y = 0 ; y < couche -> hauteur_entree ; y ++){
        for (int x = 0 ; x < couche -> largeur_entree ; x ++){

            application_filtre_convolution(x, y, couche, Sh, dst_h); //on applique le filtre de convolution sur chaque pixel de l'image d'entrée
        }
    }

    //masque vertical
    for(int y = 0 ; y < couche -> hauteur_entree ; y ++){
        for (int x = 0 ; x < couche -> largeur_entree ; x ++){

            application_filtre_convolution(x, y, couche, Sv, dst_v); //on applique le filtre de convolution sur chaque pixel de l'image d'entrée
        }
    }

    //module des deux masques 
     // tableau final de destination (module : horizontal^2 + vertical^2)
    for (int y = couche -> hauteur_sortie ; y < couche ->largeur_sortie; y++) {
        for (int x = 0; x < couche ->largeur_sortie; x++) {
            int index = y * couche -> largeur_sortie + x;
            double module = sqrt(dst_h[index] * dst_h[index] + dst_v[index] * dst_v[index]);
            if (module > 255) {
                module = 255;
            }
            couche -> sortie[index] = (unsigned char)module;
        }
    }


}

void application_filtre_convolution (int x, int y, ConvLayer *couche , int *masque , float *dst ){

    //on considère que r = 1
    int r = 1 ;

    int Y = 0 ; 

    for (int i = 0; i < couche -> taille_filtre ; i++) {
        for (int j = 0; j < couche -> taille_filtre; j++) {
            int pixel_x = x + j - r; // décalage pour centrer le masque
            int pixel_y = y + i - r; // décalage pour centrer le masque

            // Vérifier si les coordonnées sont dans les limites de l'image
            if (pixel_x >= 0 && pixel_x < couche -> largeur_entree && pixel_y >= 0 && pixel_y < couche -> hauteur_entree) {
                int index = pixel_y * couche -> largeur_entree + pixel_x;
                Y += couche -> entree[index] * masque[i * couche -> taille_filtre + j];
            }
        }
    }
    //stocker le résultat de la convolution dans le tableau de destination (on y met ici l'indice du pixel traité avec le filtre )
    
    dst[y * couche -> largeur_sortie + x] = Y;


}
//PLUS TARD
void conv2d_backward(
    ConvLayer *couche,
    const float *gradient_sortie){
    }