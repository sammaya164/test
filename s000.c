/*
* Copyright (c) 2026 Sammaya164
* SPDX-License-Identifier: MIT
*/

/* C言語でニューラルネットワークを作る Lv.18 中間データをSequentialで一元管理する */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/* ===== Vector ===== */

/* ベクトル */
typedef struct
{
    /* サイズ */
    int size;

    /* データ */
    double* data;

} Vector;


/* ベクトル生成 */
Vector vector_create(int size)
{
    Vector vector;

    vector.size = size;
    vector.data = calloc(size, sizeof(double));

    /* メモリ確保に失敗した場合 */
    if (vector.data == NULL)
    {
        fprintf(stderr, "vector_create: Memory allocation failed.\n");
        vector.size = 0;
    }

    return vector;
}


/* ベクトルのメモリ解放 */
void vector_destroy(Vector* pVector)
{
    if (pVector->data != NULL)
    {
        free(pVector->data);
        pVector->data = NULL;
    }

    pVector->size = 0;
}


/* ベクトルのコピー */
void vector_copy(const Vector* v1, Vector* v2)
{
    /* サイズが一致しない場合 */
    if(v1->size != v2->size)
    {
        fprintf(stderr, "vector_copy: Vector sizes do not match.\n");
        return;
    }

    /* v2 ← v1 */
    for(int i = 0; i < v2->size; i++)
        v2->data[i] = v1->data[i];
}

/* ===== Matrix ===== */

/* 行列 */
typedef struct
{
    /* 行数 */
    int rows;

    /* 列数 */
    int cols;

    /* データ */
    double* data;

} Matrix;


/* 行列生成 */
Matrix matrix_create(int rows, int cols)
{
    Matrix matrix;

    matrix.rows = rows;
    matrix.cols = cols;

    matrix.data = calloc(rows * cols, sizeof(double));

    /* メモリ確保に失敗した場合 */
    if (matrix.data == NULL)
    {
        fprintf(stderr, "matrix_create: Memory allocation failed.\n");
        matrix.rows = 0;
        matrix.cols = 0;
    }

    return matrix;
}


/* 行列のメモリ解放 */
void matrix_destroy(Matrix* pMatrix)
{
    if (pMatrix->data != NULL)
    {
        free(pMatrix->data);
        pMatrix->data = NULL;
    }

    pMatrix->rows = 0;
    pMatrix->cols = 0;
}


/* 行列の要素取得 */
double matrix_get(const Matrix* m,  int r, int c)
{
    /* 行列の添字が有効範囲を超えている場合 */
    if (r < 0 || r >= m->rows || c < 0 || c >= m->cols)
    {
        fprintf(stderr, "matrix_get: Matrix index out of bounds (r=%d, c=%d).\n", r, c);
        return 0.0;
    }

    return m->data[r * m->cols + c];
}


/* 行列の要素設定 */
void matrix_set(Matrix* m, int r, int c, double value)
{
    /* 行列の添字が有効範囲を超えている場合 */
    if (r < 0 || r >= m->rows || c < 0 || c >= m->cols)
    {
        fprintf(stderr, "matrix_set: Matrix index out of bounds (r=%d, c=%d).\n", r, c);
        return;
    }

    m->data[r * m->cols + c] = value;
}


/* 行列の要素に値を加える */
void matrix_add(Matrix* m, int r, int c, double value)
{
    /* 行列の添字が有効範囲を超えている場合 */
    if (r < 0 || r >= m->rows || c < 0 || c >= m->cols)
    {
        fprintf(stderr, "matrix_add: Matrix index out of bounds (r=%d, c=%d).\n", r, c);
        return;
    }

    m->data[r * m->cols + c] += value;
}

/* ===== Operation ===== */

/* Matrix × Vector */
void matrix_mul_vector(const Matrix* m, const Vector* x, Vector* y)
{
    /* サイズが一致しない場合 */
    if (m->cols != x->size || m->rows != y->size)
    {
        fprintf(stderr, "matrix_mul_vector: Sizes do not match.\n");
        return;
    }

    /* y ← m × x */
    for (int r = 0; r < m->rows; r++)
    {
        double sum = 0;

        for (int c = 0; c < m->cols; c++)
            sum += matrix_get(m, r, c) * x->data[c];

        y->data[r] = sum;
    }
}


/* Matrix ^ T × Vector */
void matrix_transpose_mul_vector(const Matrix* m, const Vector* x, Vector* y)
{
    /* サイズが一致しない場合 */
    if (m->rows != x->size || m->cols != y->size)
    {
        fprintf(stderr, "matrix_transpose_mul_vector: Sizes do not match.\n");
        return;
    }

    /* y ← m^T × x */
    for(int c = 0; c < m->cols; c++)
    {
        double sum = 0;
        
        for(int r = 0; r < m->rows; r++)
            sum += matrix_get(m, r, c) * x->data[r];
        
        y->data[c] = sum;
    }
}


/* 行列の1行をベクトルとして取得 */
Vector matrix_get_row(const Matrix* m, int row)
{
    Vector v = vector_create(m->cols);

    for(int c = 0; c < m->cols; c++)
        v.data[c] = matrix_get(m, row, c);

    return v;
}

/* ===== 活性化関数 ===== */

/* シグモイド関数 */
double sigmoid(double x)
{
    return 1.0 / (1.0 + exp(-x));
}


/* シグモイド関数の逆伝搬 */
double sigmoid_backward(double y, double dy)
{
    return y * (1 - y) * dy;

}

/* ===== 損失関数 ===== */

/*
    二乗和誤差 (Sum of Squared Errors)

        L = (1/2) * Σ(y - t)^2

        t : 正解値
        y : 推論値
*/
double sse(const Vector* pY, const Vector* pT)
{
    double sum = 0.0;

    for(int i = 0; i < pT->size; i++)
    {
        double error = pT->data[i] - pY->data[i];
        sum += error * error;
    }

    return 0.5 * sum;
}
/* sse関数は使用してませんが、参考のため残します */


/*
    二乗和誤差の微分

        dL/dy = y - t

        t : 正解値
        y : 推論値
*/
void sse_derivative(const Vector* pY, const Vector* pT, Vector* pDy)
{
    for(int i = 0; i < pT->size; i++)
        pDy->data[i] = pY->data[i] - pT->data[i];
}

/* ===== 基底Layer ===== */

typedef struct Layer Layer;

struct Layer
{
    /* Forward */
    void (*forward)(Layer* layer, const Vector* input, Vector* output);

    /* Bacward */
    void (*backward)(Layer* layer, const Vector* input, const Vector* output, const Vector* dOutput, Vector* dInput);

    /* Update */
    void (*update)(Layer* layer, double lr);

    /* Destroy */
    void (*destroy)(Layer* layer);

     /* 入力のサイズ */
    int input_size;

    /* 出力のサイズ */
    int output_size;
};

/* ===== Linear Layer ===== */

/* Linear */
typedef struct
{
    /* 基底Layerを先頭メンバーに埋め込む */
    Layer base;             

    /* 重み */
    Matrix weight;
    
    /* 重みの勾配 */
    Matrix dWeight;
    
    /* バイアス */
    Vector bias;
    
    /* バイアスの勾配 */
    Vector dBias;
    
} Linear;


/* Xavier型の一様分布による初期化 */
double xavier_init(int nIn, int nOut)
{
    double limit = sqrt(6.0 / (nIn + nOut));

    double r = (double)rand() / RAND_MAX;

    return (2.0 * r - 1.0) * limit;
}


/* 重みを乱数化 */
void linear_randomize(Linear* pLinear)
{
    /* 重みを乱数化 */
    for(int r = 0; r < pLinear->weight.rows; r++)
        for(int c = 0; c < pLinear->weight.cols; c++)
            matrix_set(&pLinear->weight, r, c, 
                xavier_init(pLinear->weight.cols, pLinear->weight.rows));
}


/* Linear Forward */
void linear_forward_impl(Layer* pLayer, const Vector* pX, Vector* pY)
{
    /* キャスト */
    Linear* pLinear = (Linear*)pLayer;

    /* y = Wx */
    matrix_mul_vector(&pLinear->weight, pX, pY);

    /* y = Wx + b */
    for(int i = 0; i < pY->size; i++)
        pY->data[i] += pLinear->bias.data[i];
}


/* Linear Backward */
void linear_backward_impl (
    Layer* pLayer,
    const Vector* pX,
    const Vector* pY,
    const Vector* pDy,
    Vector* pDx
)
{
    /* キャスト */
    Linear* pLinear = (Linear*)pLayer;

    /* 重みの勾配 */
    for(int r = 0; r < pLinear->weight.rows; r++)
        for(int c = 0; c < pLinear->weight.cols; c++)
            matrix_set(
                &pLinear->dWeight,
                r, 
                c, 
                pDy->data[r] * pX->data[c]
            );

    /* バイアスの勾配 */
    vector_copy(pDy, &pLinear->dBias);

    /* 入力の勾配 */
    matrix_transpose_mul_vector(&pLinear->weight, pDy, pDx);

    /* 使用しない引数 */
    (void)pY;
}


/* Linear Update */
void linear_update_impl(Layer* pLayer, double lr)
{
    /* キャスト */
    Linear* pLinear = (Linear*)pLayer;

    /* 重み更新 */
    for(int r = 0; r <pLinear->weight.rows; r++)
        for(int c = 0; c < pLinear->weight.cols; c++)
            matrix_add(&pLinear->weight, r, c, 
                - lr * matrix_get(&pLinear->dWeight, r, c));

    /* バイアス更新 */
    for(int r = 0; r <pLinear->weight.rows; r++)
        pLinear->bias.data[r] -= lr * pLinear->dBias.data[r];
}


/* Linearのメモリ解放 */
void linear_destroy_impl(Layer* pLayer)
{
    /* キャスト */
    Linear* pLinear = (Linear*)pLayer;

    /* メモリ解放 */
    matrix_destroy(&pLinear->weight);
    matrix_destroy(&pLinear->dWeight);
    vector_destroy(&pLinear->bias);
    vector_destroy(&pLinear->dBias);
}


/* Linear生成 */
Linear linear_create(int inputSize, int outputSize)
{
    Linear linear = {0};

    linear.base.forward = linear_forward_impl;
    linear.base.backward = linear_backward_impl;
    linear.base.update = linear_update_impl;
    linear.base.destroy = linear_destroy_impl;

    linear.base.input_size = inputSize;
    linear.base.output_size = outputSize;

    linear.weight = matrix_create(outputSize, inputSize);
    linear.dWeight = matrix_create(outputSize, inputSize);
    linear.bias = vector_create(outputSize);
    linear.dBias = vector_create(outputSize);
    
    return linear;
}

/* ===== Activation Layer ===== */

/* Forward用の関数ポインタ型 */
typedef double (*ActivationForward)(double);


/* Backward用の関数ポインタ型 */
typedef double (*ActivationBackward)(double, double);


/* Activation */
typedef struct
{
    /* 基底Layerを先頭メンバーに埋め込む */
    Layer base;

    /* Forward用の関数ポインタ */
    ActivationForward activation_forward;

    /* Backward用の関数ポインタ */
    ActivationBackward activation_backward;

} Activation;


/* Activation Forward */
void activation_forward_impl(Layer* pLayer, const Vector* pX, Vector* pY)
{
    /* キャスト */
    Activation* pActivation = (Activation*)pLayer;

    /* y = activation(x) */
    for(int i = 0; i < pX->size; i++)
        pY->data[i]
            = pActivation->activation_forward(pX->data[i]);
}


/* Activation Backward */
void activation_backward_impl (
    Layer* pLayer,
    const Vector* pX,
    const Vector* pY,
    const Vector* pDy,
    Vector* pDx
)
{
    /* キャスト */
    Activation* pActivation = (Activation*)pLayer;

    /* 勾配 */
    for(int i = 0; i < pDy->size; i++)
        pDx->data[i] 
            = pActivation->activation_backward(pY->data[i], pDy->data[i]);

    /* 使用しない引数 */
    (void)pX;
}


/* Activationのメモリ解放 */
void activation_destroy_impl(Layer* pLayer)
{
    /* 使用しない引数 */
    (void)pLayer;
}


/* Activation Create */
Activation activation_create(
    int size, 
    ActivationForward forward, 
    ActivationBackward backward
)
{
    Activation activation = {0};

    activation.base.forward = activation_forward_impl;
    activation.base.backward = activation_backward_impl;
    activation.base.update = NULL; /* 活性化層には更新するパラメータがない */
    activation.base.destroy = activation_destroy_impl;

    activation.base.input_size = size;
    activation.base.output_size = size;

    activation.activation_forward = forward;
    activation.activation_backward = backward;

    return activation;
}

/* ===== Sequential ===== */

typedef struct
{
    /* 層の配列 */
    Layer** layers;

    /* 層の数 */
    int layer_count;

    /* 各層の出力 */
    Vector* outputs;

    /* 各層の勾配 */
    Vector* gradients;

} Sequential;


/* Sequential生成 */
Sequential sequential_create(Layer** layers, int layerCount)
{
    Sequential seq = {0};

    seq.layer_count = layerCount;
    seq.layers = malloc(sizeof(Layer*) * layerCount);
    seq.outputs = malloc(sizeof(Vector) * (layerCount + 1));
    seq.gradients = malloc(sizeof(Vector) * (layerCount + 1));

    for (int i = 0; i < layerCount; i++)
        seq.layers[i] = layers[i];
        
    /* ネットワークの入力とその勾配 */
    seq.outputs[0] = vector_create(layers[0]->input_size);
    seq.gradients[0] = vector_create(layers[0]->input_size);
        
    /* 各層の出力とその勾配 */
    for (int i = 0; i < layerCount; i++)
    {
        seq.outputs[i + 1] = vector_create(layers[i]->output_size);
        seq.gradients[i + 1] = vector_create(layers[i]->output_size);
    }

    return seq;
}


/* Sequential Forward */
void sequential_forward(Sequential* pSeq, const Vector* pX, Vector* pY)
{
    /* 最初の層の入力 */
    vector_copy(pX, &pSeq->outputs[0]);

    /* 各層の順伝搬処理 */
    for (int i = 0; i < pSeq->layer_count; i++)
        pSeq->layers[i]->forward(pSeq->layers[i], &pSeq->outputs[i], &pSeq->outputs[i + 1]);

    /* 最後の層の出力をコピー */
    vector_copy(&pSeq->outputs[pSeq->layer_count], pY);
}


/* Sequential Backward */
void sequential_backward(Sequential* pSeq, const Vector* pDy, Vector* pDx)
{
    /* 層の数 */
    int layerCount = pSeq->layer_count;

    /* 最終出力に対する勾配を保存 */
    vector_copy(pDy, &pSeq->gradients[layerCount]);

    /* 出力側から入力側へ逆向きに計算 */
    for (int i = layerCount - 1; i >= 0; i--)
        pSeq->layers[i]->backward(
            pSeq->layers[i],
            &pSeq->outputs[i],
            &pSeq->outputs[i + 1],
            &pSeq->gradients[i + 1], 
            &pSeq->gradients[i]
        );
    
    /* 入力に対する勾配を返す */
    vector_copy(&pSeq->gradients[0], pDx);
}


/* Sequential Update */
void sequential_update(Sequential* pSeq, double lr)
{
    /* 有効なupdateをもつすべての層でパラメータを更新 */
    for (int i = 0; i < pSeq->layer_count; i++)
        if (pSeq->layers[i]->update != NULL)
            pSeq->layers[i]->update(pSeq->layers[i], lr);
}


/* Sequentialのメモリ解放 */
void sequential_destroy(Sequential* pSeq)
{
    for (int i = 0; i < pSeq->layer_count + 1; i++)
    {
        vector_destroy(&pSeq->outputs[i]);
        vector_destroy(&pSeq->gradients[i]);
    }
    
    free(pSeq->outputs);
    free(pSeq->gradients);
    free(pSeq->layers);

    pSeq->outputs = NULL;
    pSeq->gradients = NULL;
    pSeq->layers = NULL;
}

/* ===== Training / Result  ===== */

void train(Sequential* pSeq, const Matrix* pX, const Matrix* pT, double lr, int epoch)
{
    /* 最後の層の出力のサイズ */
    int outputSize = pSeq->layers[pSeq->layer_count - 1]->output_size;

    /* ベクトルを準備 */
    Vector y = vector_create(outputSize);
    Vector dy = vector_create(outputSize);
    Vector dx = vector_create(pX->cols);


    for (int e = 0; e < epoch; e++)
    {
        for (int r = 0; r < pX->rows; r++)
        {
            /* 教師データ */
            Vector input = matrix_get_row(pX, r);
            Vector target = matrix_get_row(pT, r);

            /* Forward */
            sequential_forward(pSeq, &input, &y);

            /* Lossの微分 */
            sse_derivative(&y, &target, &dy);

            /* Backward */
            sequential_backward(pSeq, &dy, &dx);

            /* Update */
            sequential_update(pSeq, lr);

            /* メモリ解放 */
            vector_destroy(&input);
            vector_destroy(&target);
        }
    }

    /* ベクトル解放 */
    vector_destroy(&y);
    vector_destroy(&dy);
    vector_destroy(&dx);
}


void vector_print(const Vector* pVector)
{
    for(int i = 0; i < pVector->size; i++)
    {
        printf("%.3f", pVector->data[i]);

        if(i < pVector->size - 1)
            printf("  ");
    }
}


void show_result(Sequential* pSeq, Matrix* pX, Matrix* pT)
{
    /* 最後の層の出力のサイズ */
    int outputSize = pSeq->layers[pSeq->layer_count - 1]->output_size;

    /* ベクトルを準備 */
    Vector y = vector_create(outputSize);

    for(int r = 0; r < pX->rows; r++)
    {
        /* 教師データ */
        Vector input = matrix_get_row(pX, r);
        Vector target = matrix_get_row(pT, r);

        /* Forward */
        sequential_forward(pSeq, &input, &y);

        /* 表示 */
        vector_print(&input);
        printf(" -> ");
        vector_print(&y);

        printf("  target = ");
        vector_print(&target);
        
        printf("\n");

        /* メモリ解放 */
        vector_destroy(&input);
        vector_destroy(&target);
    }
    
    /* ベクトル解放 */
    vector_destroy(&y);
}

/* ===== main ===== */

int main(void)
{
    srand(1);

    /* 教師データ（XORゲート） */
    double dataX[][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    double dataT[][1] = {{0}, {1}, {1}, {0}};
    
    Matrix x = matrix_create(4, 2);
    Matrix t = matrix_create(4, 1);
    
    for(int r = 0; r < x.rows; r++)
        for(int c = 0; c < x.cols; c++)
           matrix_set(&x, r, c, dataX[r][c]);

    for(int r = 0; r < t.rows; r++)
        for(int c = 0; c < t.cols; c++)
            matrix_set(&t, r, c, dataT[r][c]);

    /* 隠れ層のサイズ */
    int hiddenSize = 3;

    /* Linear */
    Linear linear1 = linear_create(2, hiddenSize);
    Linear linear2 = linear_create(hiddenSize, 1);
    linear_randomize(&linear1);
    linear_randomize(&linear2);

    /* Activation */
    Activation activation1 =
        activation_create(hiddenSize, sigmoid, sigmoid_backward);
    Activation activation2 =
        activation_create(1, sigmoid, sigmoid_backward);

    /* baseは各派生構造体の先頭メンバーなので、そのアドレスをLayer*として渡せる */
    Layer* layers[] = {
        &linear1.base,
        &activation1.base,
        &linear2.base,
        &activation2.base
    };
    
    /* Sequentialを生成 */
    Sequential seq = sequential_create(layers, (int)(sizeof(layers) / sizeof(layers[0])));

    /* 学習 */
    double lr = 0.5;
    int epoch = 2000;
    train(&seq, &x, &t, lr, epoch);

    /* 結果を表示 */ 
    printf("=== Result ===\n");
    show_result(&seq, &x, &t);

    /* メモリ解放 */
    sequential_destroy(&seq);
    matrix_destroy(&x);
    matrix_destroy(&t);

    /* 各Layerのdestroy関数を呼び、内部リソースを解放 */
    linear1.base.destroy(&linear1.base);
    activation1.base.destroy(&activation1.base);
    linear2.base.destroy(&linear2.base);
    activation2.base.destroy(&activation2.base);

    return 0;
}
