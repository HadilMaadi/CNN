#include <stdio.h>
#include "dense.h"
#include <math.h>
#include <stdlib.h>


void dense_init(DenseLayer *couche, int taille_entree, int nombre_neurone){
   
    couche -> taille_entree = taille_entree;
    couche -> nombre_neurone = nombre_neurone;

    //allocation mémoire des poids
    size_t nb_poids = taille_entree * nombre_neurone;
    couche -> poids = (float *)malloc( (size_t)nb_poids * sizeof(float)) ;

    //initialisation des poids entre -1 et 1 
    float echelle = sqrtf(2.0f / (float)(taille_entree));

    for (size_t i = 0; i < nb_poids; i++) {
        float alea = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;

        couche->poids[i] = alea * echelle;
    }
    //allocation mémoire des biais
    int nb_biais = couche -> nombre_neurone ; 
    couche -> biais = (float*)calloc( nb_biais , sizeof(float)) ; 

    //allocation des neurones de sortie
    couche -> neurone_sortie = (float*)malloc( nombre_neurone * sizeof(float)) ; 
};


void dense_layer(DenseLayer *couche, float *entree){
    couche -> entree = entree;
    //parcourt 10 neurones
    //chaque neuronne a 1600 poids et 1 biais
    for (int j = 0 ; j < couche -> nombre_neurone ; j++){
        //initialisation avec biais du neurone
        float somme = couche -> biais[j];
        for (int i = 0; i < couche -> taille_entree  ; i++){
            somme += entree[i] * couche -> poids[j* couche -> taille_entree + i ];
        }
        couche -> neurone_sortie[j] = somme; 
    }


}