#include <stdio.h>
#include "conv.h"
#include "load_mnist.h"
#include <math.h>

//initialisation de la couche de convolution
int conv2d_init( 
    ConvLayer *couche,
    float *entree,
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

    size_t taille_entree = (size_t)hauteur_entree * largeur_entree * canaux_entree ;
    size_t taille_sortie = (size_t)((couche -> hauteur_entree + 2 * couche -> padding - couche -> taille_filtre ) / couche -> stride ) + 1 ;
    size_t nb_poids = (size_t)nombre_filtres * canaux_entree * taille_filtre * taille_filtre ; 
    size_t nb_biais = (size_t)nombre_filtres;

    couche -> entree = (float *)malloc(taille_entree * sizeof(float));
    couche -> sortie = (float *)malloc(taille_sortie * taille_sortie * nombre_filtres * sizeof(float));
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
    
    
    //pas de free ici pour l'instant 
    return 0 ;
} 

//etape convolution générale (conv1 et conv2)
void conv2d_forward(
    ConvLayer *couche, 
    float *entree
){
    couche -> entree = entree;

    //on longe le nombre de filtre 
    for ( int f = 0 ; f < couche -> nombre_filtres; f++){
        //on longe l'image de sortie
        for (int y_sortie; y_sortie < couche -> hauteur_sortie ; y_sortie++){
            for (int x_sortie ; x_sortie < couche -> largeur_sortie ; x_sortie++){
                //application du filtre numéro f sur chaque pixel de l'image d'entrée
                // à partir des pixels de l'image de sortie
                application_filtre_convolution (f, x_sortie, y_sortie, couche);

            }

        }


    }
   
  

}

void application_filtre_convolution (int x, int y, ConvLayer *couche , float *dst ){

   
    //on applique le filtre sur son c nombre de canaux d'entrée (profondeur du filtre)
    for (int numero_canal = 0 ; numero_canal < couche -> canaux_entree ; numero_canal++){
        //rentre dans le filtre de convolution 3x3 
        for (int y_filtre = 0 ; y_filtre < couche -> taille_filtre ; y_filtre++){
            for (int x_filtre = 0; x_filtre < couche -> taille_filtre ; x_filtre++){
                //calcul des coordonnées des pixels de l'image d'entrée
                //a partir des coordonnées de la sortie
                int pixel_entree_x = 0 ; 
                int pixel_entree_y = 0;

                //vérifie si les coordonnées dépasse pas les dimensions de l'image d'entrée
                if (pixel_entree_x >= 0 && pixel_entree_x < couche -> largeur_entree && pixel_entree_y >=0 && pixel_entree_y < couche -> hauteur_entree){

                    //calcule l'index (1D) du pixel d'entrée

                    //calcule l'index (1D) du filtre 


                    //somme les produits des pixels de l'entrée et du filtre --> résultat 
                     
                }



            }

        }
        //index 


    }


}
//PLUS TARD
void conv2d_backward(
    ConvLayer *couche,
    const float *gradient_sortie){
    }