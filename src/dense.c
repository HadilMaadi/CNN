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
    float somme_expo = couche -> neurone_sortie[0];
    for (int j = 0 ; j < couche -> nombre_neurone ; j++ ){
        couche -> neurone_sortie[j] = expf(couche -> neurone_sortie[j]- valeur_max);
        somme_expo += couche -> neurone_sortie[j]; 
    }

    //calcul des probabilités (on remettielle toute les proba sur 100 --> comme ça addition = 1)
    for (int i = 0 ; i < couche -> nombre_neurone ; i++){
        couche -> neurone_sortie[i] = (couche -> neurone_sortie[i])/somme_expo ; 

    }


}; 

void dense_init(DenseLayer *couche, int taille_entree, int nombre_neurone ){
   
    couche -> taille_entree = taille_entree;
    couche -> nombre_neurone = nombre_neurone;

    //allocation mémoire erreur_recue
    couche -> erreur_recue = (float*)malloc((size_t)taille_entree * sizeof(float));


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
    //allocation des gradients
    couche-> erreur_recue = (float *)calloc(taille_entree, sizeof(float));
};

void dense1_forward(DenseLayer *couche, float *entree){
    couche -> entree = entree;
    //parcourt 10 neurones
    //chaque neuronne a 1600 poids et 1 biais
    for (int j = 0 ; j < couche -> nombre_neurone ; j++){
        //initialisation avec biais du neurone --> on additionne avec le biais (un biais par neurone)
        float somme = couche -> biais[j];
        for (int i = 0; i < couche -> taille_entree  ; i++){
            somme += entree[i] * couche -> poids[j* couche -> taille_entree + i ];
        }
        couche -> neurone_sortie[j] = somme; 
    }
        for(int i = 0; i < couche -> nombre_neurone ; i++){
            dense_relu(&couche -> neurone_sortie[i]);

        }
    }

void dense2_forward (DenseLayer *couche, float *entree){
    //parcours toute les sorties et les calcul avec les poids 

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

    //fonction softmax
    softmax(couche);
}


// rétropopagation

void dense1_backward(DenseLayer *couche, float *tableau_erreur_d2, float taux_apprentissage){

    
    //initialise le tableau d'erreur de Dense1
    for (int i =0 ; i < couche -> taille_entree ; i++ ){
        couche -> erreur_recue[i] = 0.0f ; //à 0
    }
    //pour 128 neurones cette fois ci
    for ( int j = 0 ; j < couche -> nombre_neurone; j++){
        //1600 poids de chaque neurones

        float delta = 0.0f;
        if (tableau_erreur_d2[j] > 0.0f){
            delta = tableau_erreur_d2[j] ; 
        }

        for( int i = 0 ; i < couche -> taille_entree; i++){
            //ajout dans le tableau d'erreur 
            size_t index = (size_t)j* couche -> taille_entree + i ;  
            couche -> erreur_recue[i] += delta * couche -> poids[index]; 

            //mise à jour des poids
            couche -> poids[index] -= taux_apprentissage * (couche -> entree[i]* delta) ; 
        }
         //calcul des biais
            couche -> biais[j] -= taux_apprentissage * delta ;



    }
        }


void dense2_backward(DenseLayer *couche, int bonne_reponse ,float taux_apprentissage){
    //envoi un tableau d'erreur de taille d'entrée -> 128 -> nombre_neurone de Dense 1 


    //initialiser le tableau d'erreur
    for (int i = 0 ; i < couche -> taille_entree ; i++){
        couche -> erreur_recue[i] = 0.0f; 
    }

    //calcul du delta et modification des valeurs de neurone_sortie
    //parcours 10 neurones 
    for (int j =0  ; j < couche -> nombre_neurone ; j++ ){
        
        float cible = 0.0f ; 
        if (j == bonne_reponse ){
            cible = 1.0f; 
        }

        float delta = couche->neurone_sortie[j] - cible;
        //on parcours 128 entrée de chaque neurone
        for (int i = 0 ; i < couche -> taille_entree ; i++ ){

            size_t index = (size_t)j* couche -> taille_entree + i; 
            //propager l'erreur (i don't understand)
            //1280 taille erreur_recue
            couche -> erreur_recue[i] += delta * couche -> poids[index]; 

            //mise à jour des poids et du biais(du neurone)
            couche -> poids[index] -= taux_apprentissage * (delta * couche->entree[i]) ; 
            couche -> biais[j] -= taux_apprentissage * delta ;
        }


    }


};
