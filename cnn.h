#ifndef CNN_H
#define CNN_H

//dimension de l'image MNIST
#define IMAGE_WIDTH 28
#define IMAGE_HEIGHT 28

//dimension du filtre de convolution
#define FILTER_SIZE 3


//indice pour accéder à un pixel de l'image MNIST
#define INDEX(ligne, colonne, profondeur) ((ligne) * IMAGE_WIDTH + (colonne)) ; 

// lecture du dataset MNIST
void lecture_mnist() ; 

// création de n filtre de convolution à tester sur l'image d'entrée 
void Conv2D_layer(int n, int W,unsigned int X,int h, int w, int b);

// fonction d'activation ReLU (Rectified Linear Unit)
void ReLU(int x) ;

//reduction de dimension 
void Maxpooling_layer(int h, int w, int b);

// aplatissage tableau 2D en tableau 1D
void Flatten () ; 

// couche dense du réseau de neurones
void Dense_layer() ;


// etape d'apprentissage du réseau de
void apprentissage() ;
//étape de test des 10 000 images du dataset MNIST restantes
void test () ; 






#endif /* CNN_H */