
#include"load_mnist.h"
#include "conv.h"
#include "max_pooling.h"
#include "dense.h"
#include <stdio.h>

// à plus grande échelle 


#define LEARNING_RATE 0.01  //0.005f

//#define EPOCH = 15 --> nombre de fois que l'on va passer sur l'ensemble des 60 000 images 



int main(){
    image img ; 
    float input[28*28] ; 


    open_training_files() ;
    //lire la 1ere image d'indice 0 ou indice aléatoire ?
    read_training_image(0, &img) ; 

    //normaliser l'image pour traitement
    for (int i = 0 ; i < 28*28 ; i++){
        //transformer les valeurs de 0 à 255 en valeurs dans [0,1]
        // ASCII en float
        input[i] = (float)img.imgbuf[i] / 255.0f ; 
    }

    //test de la couche de convolution
    ConvLayer conv1 ;
    conv_init(&conv1, 28, 28, 1,32, 3,1,0);
    conv_forward(&conv1, input) ;
    
    //test
    printf("Convolution 1 ");
    printf("Dimension de la sortie : hauteur %d x \n largeur %d  \n canaux  x %d ", conv1.hauteur_sortie, conv1.largeur_sortie, conv1.canaux_sortie);

    printf("Filtre 0 (centre 5x5) :\n");
    for (int y = 11; y < 16; y++) {
        for (int x = 11; x < 16; x++) {
            size_t idx = (size_t)0 * (conv1.hauteur_sortie * conv1.largeur_sortie)
                       + (size_t)y * conv1.largeur_sortie + x;
            printf("%7.3f ", conv1.sortie[idx]);
        }
        printf("\n");
    }

    // 3. Comparer le même pixel central sur le Filtre 0 vs Filtre 1
    size_t idx_f0 = (size_t)0 * (26 * 26) + 13 * 26 + 13;
    size_t idx_f1 = (size_t)1 * (26 * 26) + 13 * 26 + 13;
    printf("Centre (13,13) -> Filtre 0 : %.4f | Filtre 1 : %.4f\n",
           conv1.sortie[idx_f0], conv1.sortie[idx_f1]);

    //récupérer le fichier après conv1
    //test


    //test max_pooling 
    MaxPoolingLayer pool1;
    init_max_pooling(26,26,32,2,&pool1);
    maxpooling_forward(&pool1, conv1.sortie);

    //afficher le contenu de la sortie après le maxpooling
    printf("MaxPooling 1"); 
    printf("Dimension de la sortie après MaxPooling 1 Hauteur %d \n Largeur %d \n Nb canaux %d",pool1.hauteur_sortie, pool1.largeur_sortie, pool1.canaux_sortie ); 
    //contenu du bloc sur un canal (0)
    printf("\nCanal 0 après MaxPooling (13x13) :\n");
    for (int y = 0; y < pool1.hauteur_sortie; y++) {
        for (int x = 0; x < pool1.largeur_sortie; x++) {
            size_t idx = (size_t)0 * (pool1.hauteur_sortie * pool1.largeur_sortie)
                       + (size_t)y * pool1.largeur_sortie + x;
            printf("%6.3f ", pool1.sortie[idx]);
        }
        printf("\n");
    }

    //2ème étape
    ConvLayer conv2 ; 
    conv_init (&conv2,13,13,32,64,3,1,0);
    conv_forward(&conv2,pool1.sortie);
    //test

    printf("Convolution 2 ");
    printf("Dimension de la sortie : hauteur %d x \n largeur %d  \n canaux  x %d ", conv2.hauteur_sortie, conv2.largeur_sortie, conv2.canaux_sortie);

    printf("Filtre 0 (centre 5x5) :\n");
    for (int y = 11; y < 16; y++) {
        for (int x = 11; x < 16; x++) {
            size_t idx = (size_t)0 * (conv2.hauteur_sortie * conv2.largeur_sortie)
                       + (size_t)y * conv2.largeur_sortie + x;
            printf("%7.3f ",conv2.sortie[idx]);
        }
        printf("\n");
    }

    // 3. Comparer le même pixel central sur le Filtre 0 vs Filtre 1
    size_t idx_conv2_f0 = (size_t)0 * (11 * 11) + 5 * 11 + 5;
    size_t idx_conv2_f1 = (size_t)1 * (11 * 11) + 5 * 11 + 5;
    printf("Centre (5,5) -> Filtre 0 : %.4f | Filtre 1 : %.4f\n",
           conv2.sortie[idx_conv2_f0], conv2.sortie[idx_conv2_f1]);


    //MaxPooling 2
    MaxPoolingLayer pool2;
    init_max_pooling(11,11,64,2,&pool2);
    maxpooling_forward(&pool2,conv2.sortie); 
    printf("MaxPooling 2 \n");
    printf("Dimension de sortie : Hauteur : %d Largeur : %d Canaux %d",pool2.hauteur_sortie, pool2.largeur_sortie , pool2.canaux_sortie );

     //contenu du bloc sur un canal (0)
    printf("\nCanal 0 après MaxPooling (5x5) :\n");
    for (int y = 0; y < pool2.hauteur_sortie; y++) {
        for (int x = 0; x < pool2.largeur_sortie; x++) {
            size_t idx = (size_t)0 * (pool2.hauteur_sortie * pool2.largeur_sortie)
                       + (size_t)y * pool2.largeur_sortie + x;
            printf("%6.3f ", pool2.sortie[idx]);
        }
        printf("\n");
    }

    DenseLayer dense1; 
    dense_init(&dense1, 1600,128); 
    dense1_forward(&dense1,pool2.sortie);
    printf("\nCouche Dense 1 (%d neurones) :\n", dense1.nombre_neurone); 
    for (int i = 0; i < dense1.nombre_neurone; i++) {
        printf("Neurone %3d : %7.4f\n", i, dense1.neurone_sortie[i]);
    }

    DenseLayer dense2; 
    dense_init(&dense2,128,10);
    dense2_forward(&dense2,dense1.neurone_sortie);
    printf("\nCouche Dense 2 (%d neurones) :\n", dense2.nombre_neurone); 
    for (int i = 0; i < dense2.nombre_neurone; i++) {
        printf("Neurone %3d : %7.4f\n", i, dense2.neurone_sortie[i]);
    }

    //
    //BACKPROPAGATION
    //

    int label = (int)img.label;
    float proba_avant = dense2.neurone_sortie[label];
    printf("Vrai chiffre de l'image : %d\n", label);
    printf("Proba predite AVANT learning : %.4f\n", proba_avant);

    // --- BACKPROPAGATION ---
    printf("\n--- BACKPROPAGATION - APPRENTISSAGE ---\n");
    dense2_backward(&dense2, label, LEARNING_RATE);
    dense1_backward(&dense1, dense2.erreur_recue, LEARNING_RATE);

    // Vérification rapide que les erreurs ne sont pas vides / NaN
    printf("Exemple erreur dense2 -> dense1 (neurone 0) : %.6f\n", dense2.erreur_recue[0]);
    printf("Exemple erreur dense1 -> pool2  (case 0)    : %.6f\n", dense1.erreur_recue[0]);

    // --- TEST : on relance le forward sur la même image ---   
    dense1_forward(&dense1, pool2.sortie); 
    dense2_forward(&dense2, dense1.neurone_sortie);

    float proba_apres = dense2.neurone_sortie[label];
    printf("Proba predite APRES learning : %.4f\n", proba_apres);

    if (proba_apres > proba_avant) {
        printf("SUCCES : la probabilite du bon chiffre a augmente !\n");
    } else {
        printf("ATTENTION : la probabilite n'a pas augmente.\n");
    }
    

    maxpooling_backward(&pool2,dense1.erreur_recue); 
    // 1. Afficher le coin haut-gauche (4x4) du canal 0 pour voir les blocs 2x2
    printf("\n--- TEST MAXPOOLING2 BACKWARD (Canal 0, coin 4x4) ---\n");
    for (int y = 0; y < 4; y++) {
        for (int x = 0; x < 4; x++) {
            int idx = y * pool2.largeur_entree + x;
            printf("%9.5f ", pool2.erreur_recue[idx]);
    }
        printf("\n");
    }

    // 2. Compter combien de pixels ont reçu une erreur non nulle
    int nb_non_nuls = 0;
    int taille_totale = pool2.canaux_entree * pool2.hauteur_entree * pool2.largeur_entree;
    for (int i = 0; i < taille_totale; i++) {
        if (pool2.erreur_recue[i] != 0.0f) {
            nb_non_nuls++;
        }
    }
    printf("Pixels non nuls : %d / %d (max attendu : %d)\n",
        nb_non_nuls,
        taille_totale,
        pool2.canaux_sortie * pool2.hauteur_sortie * pool2.largeur_sortie);

    conv_backward(&conv2,pool2.erreur_recue,LEARNING_RATE); 
    maxpooling_backward(&pool1,conv2.erreur_recue) ; 
    conv_backward(&conv1,pool1.erreur_recue, LEARNING_RATE); 
    // 1. Vérification rapide de conv2.erreur_recue (taille attendue : 13x13x32 = 5408)
int taille_conv2_err = conv2.canaux_entree * conv2.hauteur_entree * conv2.largeur_entree;
int non_nuls_conv2 = 0;
float min_c2 = 0.0f, max_c2 = 0.0f;
for (int i = 0; i < taille_conv2_err; i++) {
    float v = conv2.erreur_recue[i];
    if (v != 0.0f) non_nuls_conv2++;
    if (v < min_c2) min_c2 = v;
    if (v > max_c2) max_c2 = v;
}
printf("\n--- TEST CONV2 BACKWARD ---\n");
printf("Non nuls : %d / %d | Min : %.6f | Max : %.6f\n",
       non_nuls_conv2, taille_conv2_err, min_c2, max_c2);

// 2. Vérification de pool1.erreur_recue (taille attendue : 26x26x32 = 21632)
int taille_pool1_err = pool1.canaux_entree * pool1.hauteur_entree * pool1.largeur_entree;
int non_nuls_pool1 = 0;
for (int i = 0; i < taille_pool1_err; i++) {
    if (pool1.erreur_recue[i] != 0.0f) non_nuls_pool1++;
}
    printf("\n--- TEST MAXPOOLING1 BACKWARD ---\n");
    printf("Non nuls : %d / %d (max attendu : %d)\n",
       non_nuls_pool1, taille_pool1_err,
       pool1.canaux_sortie * pool1.hauteur_sortie * pool1.largeur_sortie);

    // 3. Vérification de conv1.erreur_recue (taille attendue : 28x28x1 = 784)
    int taille_conv1_err = conv1.canaux_entree * conv1.hauteur_entree * conv1.largeur_entree;
    int non_nuls_conv1 = 0;
    float min_c1 = 0.0f, max_c1 = 0.0f;
    for (int i = 0; i < taille_conv1_err; i++) {
        float v = conv1.erreur_recue[i];
        if (v != 0.0f) non_nuls_conv1++;
        if (v < min_c1) min_c1 = v;
        if (v > max_c1) max_c1 = v;
    }
    printf("\n--- TEST CONV1 BACKWARD ---\n");
    printf("Non nuls : %d / %d | Min : %.6f | Max : %.6f\n",
       non_nuls_conv1, taille_conv1_err, min_c1, max_c1);
    close_training_files();

    return 0 ;
}