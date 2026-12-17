#include <stdio.h>
#include "dense.h"
#include <math.h>
#include <stdlib.h>


void dense_relu(float *x){
    if (*x < 0){ 
        *x = 0 ;
    }
    else { 
        *x = *x ; 
    }
}

void softmax(DenseLayer *couche){

    //on regarde la valeur du neurone maximale
    float valeur_max = 0.0f ; 
    for (int i = 0 ; i < couche -> nombre_neurone ; i++){
        if (couche -> neurone_sortie[i]> valeur_max){
            valeur_max = couche -> neurone_sortie[i];
        }
    }

    //calcule l'exponentielle de la soustraction de chaque sortie de neurone avec valeur_max
    //on somme ces résultats 
    float somme_expo = 0.0f;
    for (int j = 0 ; j < couche -> nombre_neurone ; j++ ){
        couche -> neurone_sortie[j] = expf(couche -> neurone_sortie[j]- valeur_max);
        somme_expo += couche -> neurone_sortie[j]; 
    }

    //calcul des probabilités (on remettielle toute les proba sur 100 --> comme ça addition = 1)
    for (int i = 0 ; i < couche -> nombre_neurone ; i++){
        couche -> neurone_sortie[i] = (couche -> neurone_sortie[i])/somme_expo ; 

    }


}; 

void dense_init(DenseLayer *couche, int taille_entree, int nombre_neurone, ActivationCalcul type_calcul ){
    couche -> type_calcul = type_calcul;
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

void dense_forward(DenseLayer *couche, float *entree){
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

    //activation du type de calcul en fonction de la nature de la couche
    int activation_type = couche->type_calcul ; 
    if (activation_type == RELU){
        //fonction relu

        for(int i = 0; i < couche -> nombre_neurone ; i++){
            dense_relu(&couche -> neurone_sortie[i]);

        }

    }
    if (activation_type == SOFTMAX){
        //fonction softmax 
        softmax(couche);
    }


}


