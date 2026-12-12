#ifndef CNN_H
#define CNN_H

//dimension de l'image MNIST
#define LARGEUR_IMAGE 28
#define HAUTEUR_IMAGE 28

//dimension du filtre de convolution
#define FILTER_SIZE 3


//indice pour accéder à un pixel de l'image MNIST
#define INDEX(ligne, colonne) ((ligne) * LARGEUR_IMAGE + (colonne)) ; 

// lecture du dataset MNIST
void lecture_mnist() ; 



// fonction d'activation ReLU (Rectified Linear Unit)
float reLU_forward(float x);

float reLU_backward(float x) ; //peut-être faire passer le gradient en paramètre




// aplatissage tableau 2D en tableau 1D
void flatten () ; 


// etape d'apprentissage du réseau de --> 60 000 images du dataset MNIST
void apprentissage() ;

//étape de test des 10 000 images du dataset MNIST restantes
void test () ; 



#endif /* CNN_H */