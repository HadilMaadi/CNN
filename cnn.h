#ifndef CNN_H
#define CNN_H

//dimension de l'image MNIST
#define LARGEUR_IMAGE 28
#define HAUTEUR_IMAGE 28

//dimension du filtre de convolution
#define FILTER_SIZE 3


//indice pour accéder à un pixel de l'image MNIST
#define INDEX(ligne, colonne, profondeur) ((ligne) * LARGEUR_IMAGE + (colonne)) ; 

// lecture du dataset MNIST
void lecture_mnist() ; 

// création de n filtre de convolution à tester sur l'image d'entrée 
void conv2D_forward(int n, int noyau_conv,unsigned int image_entree,int hauteur, int poids, int biais);

void conv2D_backward(int n, int noyau_conv,unsigned int image_entree,int hauteur, int poids, int biais) ;


// fonction d'activation ReLU (Rectified Linear Unit)
float reLU_forward(float x);

float reLU_backward(float x) ; //peut-être faire passer le gradient en paramètre


//reduction de dimension 
// retourne ( step 1 : 13x13x32 ensuite 5 x 5 x 64)
// garde le max de chaque bloc de 2x2 pixels
void maxpooling_layer_forward(int h, int w, int b);

void maxpooling_layer_backward(int h, int w, int b) ; //peut-être faire passer le gradient en paramètre

// aplatissage tableau 2D en tableau 1D
void flatten () ; 

// couche dense du réseau de neurones


float dense_layer() ;

// etape d'apprentissage du réseau de --> 60 000 images du dataset MNIST
void apprentissage() ;

//étape de test des 10 000 images du dataset MNIST restantes
void test () ; 



#endif /* CNN_H */