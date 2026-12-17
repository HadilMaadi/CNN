#include <stdio.h>
#include "conv.h"
#include <math.h>
#include <stdlib.h>

//initialisation de la couche de convolution
//on initialise tout les paramètre et variables de la convolution
// --> utilisées pour le reste des calculs sur toute les images 
int conv_init( 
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
    //calcul des paramètre de sortie de la couche 
    couche -> hauteur_sortie = ((hauteur_entree + 2 * padding - taille_filtre ) / stride ) + 1 ;
    couche -> largeur_sortie = ((largeur_entree + 2 * padding - taille_filtre ) / stride ) + 1 ;
    couche -> canaux_sortie = nombre_filtres ;//obligé pour faire passer en paramètre à la couche suivante

    size_t taille_entree = (size_t)hauteur_entree * largeur_entree * canaux_entree ;
    size_t taille_sortie = (size_t)(couche -> hauteur_sortie * couche -> largeur_sortie * couche -> canaux_sortie) ;
    size_t nb_poids = (size_t)nombre_filtres * canaux_entree * taille_filtre * taille_filtre ; 
    size_t nb_biais = (size_t)nombre_filtres;

    couche -> entree = (float *)malloc(taille_entree * sizeof(float));
    couche -> sortie = (float *)malloc(taille_sortie * sizeof(float));
    couche -> poids = (float *)malloc(nb_poids * sizeof(float));
    couche -> biais = (float *)calloc(nb_biais, sizeof(float)); //initialisation à zéro des biais (important pour les calculs)
    
    //initialisation des poids aléatoirement entre -1.0 et 1.0
    //echelle --> permet d'éviter la croissance incontrolable des valeurs parmis les couches
    float echelle = sqrtf(2.0f / (float)(canaux_entree * taille_filtre * taille_filtre));

    for (size_t i = 0; i < nb_poids; i++) {
        float alea = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;

        couche->poids[i] = alea * echelle;
    }
    //allocation mémoire des gradients --> rétropropagation
    couche -> erreur_recue = (float*)malloc(taille_entree * sizeof(float));

    //pas de free ici pour l'instant 
    return 0 ;
} 

//etape convolution générale (conv1 et conv2)
void conv_forward(
    ConvLayer *couche, 
    float *entree
){
    couche -> entree = entree;
    //1 filtre 3x3xnb canaux --> 9 poids --> Conv1

    //on longe le nombre de filtre 
    for ( int f = 0 ; f < couche -> nombre_filtres; f++){
        //on longe l'image de sortie
        for (int y_sortie = 0 ; y_sortie < couche -> hauteur_sortie ; y_sortie++){
            for (int x_sortie = 0 ; x_sortie < couche -> largeur_sortie ; x_sortie++){
                //application du filtre numéro f sur chaque pixel de l'image d'entrée
                // à partir des pixels de l'image de sortie
                application_filtre_convolution (f, x_sortie, y_sortie, couche);

            }

        }


    }
   
} 

void relu (float *x){
    if (*x < 0){ *x = 0 ;}
    else { *x = *x ;}
}


void application_filtre_convolution (int numero_filtre, int x_sortie, int y_sortie, ConvLayer *couche ){

    //initialisation du résulat de la conv
    float resultat_conv = couche->biais[numero_filtre];

    //on applique le filtre sur son c nombre de canaux d'entrée (profondeur du filtre)
    for (int numero_canal = 0 ; numero_canal < couche -> canaux_entree ; numero_canal++){
        //rentre dans le filtre de convolution 3x3 
        for (int y_filtre = 0 ; y_filtre < couche -> taille_filtre ; y_filtre++){
            for (int x_filtre = 0; x_filtre < couche -> taille_filtre ; x_filtre++){
                //calcul des coordonnées des pixels de l'image d'entrée
                //a partir des coordonnées de la sortie
                int pixel_entree_x = x_sortie * couche -> stride - couche -> padding + x_filtre ; 
                int pixel_entree_y = y_sortie * couche -> stride - couche -> padding + y_filtre ; 

                //vérifie si les coordonnées dépasse pas les dimensions de l'image d'entrée
                if (pixel_entree_x >= 0 && pixel_entree_x < couche -> largeur_entree && pixel_entree_y >=0 && pixel_entree_y < couche -> hauteur_entree){

                    //calcule l'index (1D) du pixel d'entrée
                    size_t index_entree = (size_t)numero_canal * (couche -> hauteur_entree * couche -> largeur_entree )  + (pixel_entree_y * couche -> largeur_entree) + pixel_entree_x;
                    //calcule l'index (1D) du filtre 

                    size_t index_filtre = ((size_t)numero_filtre * couche -> canaux_entree + numero_canal ) * (couche -> taille_filtre * couche -> taille_filtre) + (y_filtre  * couche -> taille_filtre) + x_filtre ; 
                    //somme les produits des pixels de l'entrée et du filtre --> résultat 
                    resultat_conv += couche -> entree[index_entree]* couche -> poids[index_filtre] ;
                }

        
        }}
        
    }
        //index du pixel de sortie 
        // comme sortie --> par exemple 26x26x32 --> 32 filtres, donc 32 grilles de 26x26 (+ d'info)
        //application du relu sur le résultat de la convolution
        //somme des résultats de tous les canaux
        relu(&resultat_conv);
        size_t index_sortie = (size_t)numero_filtre* (couche -> hauteur_sortie * couche -> largeur_sortie) + (y_sortie * couche -> largeur_sortie + x_sortie) ;
        couche -> sortie[index_sortie] = resultat_conv ; // les biais à mettre plus tard 
    }



//repopagation
void conv_backward( ConvLayer *couche, float *tableau_erreur_pooling , float taux_apprentissage ){
    
    //initialisation du tableau d'erreur
    size_t taille_entree = couche -> canaux_entree * couche -> hauteur_entree * couche -> largeur_entree;
    size_t taille_sortie = couche -> canaux_sortie * couche -> hauteur_sortie * couche -> largeur_sortie;


    for (int i = 0; i < taille_entree ; i++){
        couche -> erreur_recue[i] = 0.0f; 
    }
    //on rentre dans la boucle des n filtres
    for (int f = 0; f < couche -> nombre_filtres ; f++){
        for (int y_sortie =0; y_sortie < couche -> hauteur_sortie ; y_sortie++){
            for (int x_sortie =0; x_sortie < couche -> largeur_sortie ; x_sortie++){
                size_t index_sortie = ((size_t) couche -> canaux_sortie * couche -> hauteur_sortie * couche -> largeur_sortie)+(y_sortie * couche -> largeur_sortie) + x_sortie;
                //sorte de relu
                float delta = 0.0f; 
                if (couche -> sortie[index_sortie]> 0.0f){
                    delta = tableau_erreur_pooling[index_sortie] ; 
                }
            
            if (delta == 0.0f){
                continue; //on passe la boucle inutile d'appliquer le delta au filtre 3x3
            }

            for (int c = 0; c < couche -> canaux_entree ; c++){
                for (int y_filtre = 0 ; y_filtre < couche -> taille_filtre ; y_filtre++){
                    for (int x_filtre = 0 ; x_filtre < couche -> taille_filtre ; x_filtre++){

                        //coordonnée pixel entree à partir des pixels de sortie
                        int pixel_x_entree = x_sortie* couche -> stride - couche -> padding + x_filtre;
                        int pixel_y_entree = y_sortie* couche -> stride - couche -> padding + y_filtre;

                        //si on est bien dans le bon margin
                        if (pixel_x_entree >= 0 && pixel_x_entree < couche -> largeur_entree && pixel_y_entree >= 0 && pixel_y_entree < couche -> hauteur_entree){
                            //calcul de l'index d'entre
                            int index_entree = (size_t)c*(couche -> hauteur_entree * couche -> largeur_entree) + (size_t)pixel_y_entree* couche -> largeur_entree + pixel_x_entree;
                            int index_filtre = ((size_t)f* couche -> canaux_entree + c)* (couche -> taille_filtre * couche -> taille_filtre)+ (size_t)y_filtre * couche->taille_filtre + x_filtre ; 
                            
                            //propagation de l'erreur
                            couche ->erreur_recue[index_entree] += delta * couche -> poids[index_filtre] ; 
                            //update
                            couche -> poids[index_filtre] -= taux_apprentissage * (delta * couche -> entree[index_entree]); 
                    } 

                    }
                   
                }
                    //update biais
                    couche -> biais[f] -= taux_apprentissage * delta ; 

            }
            
            }

        }

    }

    







}