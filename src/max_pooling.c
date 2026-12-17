#include <stdio.h>
#include "max_pooling.h"
#include <stdlib.h>


void init_max_pooling(int hauteur_entree, int largeur_entree, int canaux_entree, int stride, MaxPoolingLayer *couche){
   
    couche -> hauteur_entree = hauteur_entree ; 
    couche -> largeur_entree = largeur_entree ;
    couche -> canaux_entree = canaux_entree ; 
    couche -> stride = stride ; 

    couche -> hauteur_sortie = (hauteur_entree / stride) ;
    couche -> largeur_sortie = (largeur_entree / stride) ; 
    couche -> canaux_sortie = canaux_entree ;

    //calcul taille sortie + allocation mémoire
    size_t taille_sortie = (size_t)couche -> hauteur_sortie * couche -> largeur_sortie * couche -> canaux_sortie ; 
    couche -> sortie = (float*)malloc(taille_sortie * sizeof(float));

    //retropropa
    size_t taille_erreur = (couche ->canaux_entree * couche -> largeur_entree * couche ->hauteur_entree); 
    couche -> erreur_recue = (float*)calloc(taille_erreur, sizeof(float)) ; 
}


void maxpooling_forward(MaxPoolingLayer *couche, float *entree){
    
    couche -> entree = entree ;
    
    //reduction de dimension 
    // retourne ( step 1 : 13x13x32 ensuite step 2 : 5 x 5 x 64)
    // garde le max de chaque bloc de 2x2 pixels
    //parcours les c canaux d'entrée
    for (int c = 0 ; c < couche -> canaux_entree ; c++){
        //on rentre dans les pixels du tableau de sortie
        for ( int y_sortie = 0 ; y_sortie < couche -> hauteur_sortie ; y_sortie++){
            for ( int x_sortie = 0 ; x_sortie < couche -> largeur_sortie ; x_sortie++ ){
                float max_pool = 0 ; //mais pas ouf
                //on récupère le bloc de 2x2 du bloc d'entrée
                for (int y = 0; y < 2; y++ ){
                    for (int x = 0; x < 2 ; x++){
                        int pixel_x_entree = x_sortie * couche -> stride + x ; 
                        int pixel_y_entree = y_sortie * couche -> stride + y ; 
                        
                        int index_bloc_entree = (c * couche -> hauteur_entree * couche -> largeur_entree ) + (pixel_y_entree * couche -> largeur_entree ) + pixel_x_entree; 
                        if (max_pool < entree[index_bloc_entree]){
                            max_pool = entree[index_bloc_entree] ; 
                        }
                        
                        
                    }
                }
                //index de sortie
                size_t index_sortie = (c * couche -> hauteur_sortie * couche ->largeur_sortie) + (y_sortie * couche -> largeur_sortie) + x_sortie ; 
                couche -> sortie[index_sortie] = max_pool ; 

            }


        }
        

    }
}


void maxpooling_backward(MaxPoolingLayer *couche,float *tableau_erreur_d1){
    
    //reduction de dimension 
    //on renvoit le gradient de la couche maxpooling vers la couche précédente
    // garde le max de chaque bloc de 2x2 pixels --> corrigeant le pixel maximal du bloc 2x2

    //initialisation du tableau erreur
    int taille_entree = couche -> canaux_entree * couche -> hauteur_entree * couche -> largeur_entree;
    for (int i = 0 ; i < taille_entree ; i++){
        couche -> erreur_recue[i] = 0.0f;
    }

    //on parcours la sortie avant d'arriver à l'entrée
    for (int c=0; c < couche -> canaux_entree ; c++){
        for (int y_sortie = 0 ; y_sortie < couche -> hauteur_sortie ; y_sortie++){
            for (int x_sortie = 0 ; x_sortie < couche -> largeur_sortie ; x_sortie++){

                size_t index_sortie = (size_t)c* couche -> hauteur_sortie * couche -> largeur_sortie + (size_t)y_sortie * couche -> largeur_sortie  + x_sortie;
                //on cherche le pixel max du bloc
                int index_max = -1; 
                float valeur_max = couche -> sortie[index_sortie]; 
            
                //on récupère les coordonnées du pixel d'entrée dans le tableau d'origine (avanx maxpooling)

                for(int y = 0; y < 2; y++ ){
                    for (int x = 0 ; x < 2 ; x++ ){

                        //coordonnées + index du pixel
                        int pixel_x_entree = x_sortie * couche -> stride +x ; 
                        int pixel_y_entree = y_sortie * couche -> stride + y ; 

                        int index_entree = (c*couche -> hauteur_entree * couche -> largeur_entree) + (pixel_y_entree * couche -> largeur_entree) + pixel_x_entree ; 
                        
                        //si le pixel correspond à la valeur max c bon on le fixe
                        if (couche -> entree[index_entree] == valeur_max){
                            index_max = index_entree;
                        }

                    }
                    
                }
                couche -> erreur_recue[index_max] += tableau_erreur_d1[index_sortie];
                }
        }
                

           
   


    }




}