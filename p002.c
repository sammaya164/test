/*
* Copyright (c) 2026 Sammaya164
* SPDX-License-Identifier: MIT
*/

/* C言語でニューラルネットワークを作る Lv.20 Parameterの操作関数を追加する */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>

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
int vector_create(Vector* pVector, int size)
{
    /* まず空の状態にする */
    pVector->size = 0;
    pVector->data = NULL;

    /* サイズの検証 */
    if (size <= 0)
    {
        fprintf(stderr, "vector_create: Invalid size.\n");
        return -1;
    }

    /* double配列をゼロ初期化して確保 */
    pVector->data = calloc((size_t)size, sizeof(double));

    /* メモリ確保に失敗した場合 */
    if (pVector->data == NULL)
    {
        fprintf(stderr, "vector_create: Memory allocation failed.\n");
        return -1;
    }

    /* 成功した場合 */
    pVector->size = size;
    return 0;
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


/* ベクトルの初期化 */
void vector_zero(Vector* pDst)
{
    for(int i = 0; i < pDst->size; i++)
        pDst->data[i] = 0.0;
}


/* ベクトルのコピー */
void vector_copy(Vector* pDst, const Vector* pSrc)
{
    /* サイズの検証 */
    if (pDst->size != pSrc->size)
    {
        fprintf(stderr, "vector_copy: Vector sizes do not match.\n");
        return;
    }

    /* dst ← src */
    for(int i = 0; i < pDst->size; i++)
        pDst->data[i] = pSrc->data[i];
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
int matrix_create(Matrix* pMatrix, int rows, int cols)
{
    /* まず空の状態にする */
    pMatrix->rows = 0;
    pMatrix->cols = 0;
    pMatrix->data = NULL;

    /* サイズの検証 */
    if (rows <= 0 || cols <= 0)
    {
        fprintf(stderr, "matrix_create: Invalid size.\n");
        return -1;
    }

    /* 要素数のオーバーフローを防止 */
    if ((size_t)rows > SIZE_MAX / (size_t)cols)
    {
        fprintf(stderr, "matrix_create: Size overflow.\n");
        return -1;
    }

    size_t count = (size_t)rows * (size_t)cols;

    /* double配列をゼロ初期化して確保 */
    pMatrix->data = calloc(count, sizeof(double));

    /* メモリ確保に失敗した場合 */
    if (pMatrix->data == NULL)
    {
        fprintf(stderr, "matrix_create: Memory allocation failed.\n");
        return -1;
    }

    /* 成功した場合 */
    pMatrix->rows = rows;
    pMatrix->cols = cols;
    return 0;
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
double matrix_get(const Matrix* pSrc,  int r, int c)
{
    /* 行列の添字が有効範囲を超えている場合 */
    if (r < 0 || r >= pSrc->rows || c < 0 || c >= pSrc->cols)
    {
        fprintf(stderr, "matrix_get: Matrix index out of bounds (r=%d, c=%d).\n", r, c);
        return 0.0;
    }

    return pSrc->data[r * pSrc->cols + c];
}


/* 行列の要素設定 */
void matrix_set(Matrix* pDst, int r, int c, double value)
{
    /* 行列の添字が有効範囲を超えている場合 */
    if (r < 0 || r >= pDst->rows || c < 0 || c >= pDst->cols)
    {
        fprintf(stderr, "matrix_set: Matrix index out of bounds (r=%d, c=%d).\n", r, c);
        return;
    }

    pDst->data[r * pDst->cols + c] = value;
}


/* 行列の初期化 */
void matrix_zero(Matrix* pDst)
{
    for(int r = 0; r < pDst->rows; r++)
        for(int c = 0; c < pDst->cols; c++)
            matrix_set(pDst, r, c, 0.0);
}


/* 行列の要素に値を加える */
void matrix_add(Matrix* pDst, int r, int c, double value)
{
    /* 行列の添字が有効範囲を超えている場合 */
    if (r < 0 || r >= pDst->rows || c < 0 || c >= pDst->cols)
    {
        fprintf(stderr, "matrix_add: Matrix index out of bounds (r=%d, c=%d).\n", r, c);
        return;
    }

    pDst->data[r * pDst->cols + c] += value;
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
int matrix_get_row(const Matrix* pMatrix, int row, Vector* pVector)
{
    /* まず空の状態にする */
    pVector->size = 0;
    pVector->data = NULL;

    /* 行番号の検証 */
    if (row < 0 || row >= pMatrix->rows)
    {
        fprintf(stderr, "matrix_get_row: Row index out of bounds.\n");
        return -1;
    }

    /* ベクトル生成 */
    if (vector_create(pVector, pMatrix->cols) != 0)
        return -1;

    /* データをコピー */
    for (int c = 0; c < pMatrix->cols; c++)
        pVector->data[c] = matrix_get(pMatrix, row, c);

    return 0;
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

/* ===== Parameter ===== */

typedef struct
{
    /* 重み */
    Matrix weight;
    
    /* バイアス */
    Vector bias;
    
} Parameter;


/* Parameterのメモリ解放 */
void parameter_destroy(Parameter* pParameter)
{
    matrix_destroy(&pParameter->weight);
    vector_destroy(&pParameter->bias);
}


/* Parameter生成 */
int parameter_create(Parameter* pParameter, int outputSize, int inputSize)
{
    /* まず空の状態にする */
    *pParameter = (Parameter){0};
    
    /* 重み */
    if (matrix_create(&pParameter->weight, outputSize, inputSize) != 0)
    goto error;
    
    /* バイアス */
    if (vector_create(&pParameter->bias, outputSize) != 0)
    goto error;
    
    return 0;
    
error:
    parameter_destroy(pParameter);
    return -1;
}


/* Parameterの初期化 */
void parameter_zero(Parameter* pDst)
{
    matrix_zero(&pDst->weight);

    vector_zero(&pDst->bias);
}


/* Parameterのコピー */
void parameter_copy(Parameter* pDst, const Parameter* pSrc)
{
    /* 重み */
    for(int r = 0; r < pDst->weight.rows; r++)
        for(int c = 0; c < pDst->weight.cols; c++)
            matrix_set(&pDst->weight, 
                r, 
                c, 
                matrix_get(&pSrc->weight, r, c)
            );

    /* バイアス */
    vector_copy(&pDst->bias, &pSrc->bias);
}


/* Parameterの加算 */
void parameter_add(Parameter* pDst, const Parameter* pSrc)
{
    /* 重み */
    for(int r = 0; r < pDst->weight.rows; r++)
        for(int c = 0; c < pDst->weight.cols; c++)
            matrix_add(
                &pDst->weight, 
                r, 
                c, 
                matrix_get(&pSrc->weight, r, c)
            );

    /* バイアス */
    for(int i = 0; i < pDst->bias.size; i++)
        pDst->bias.data[i] += pSrc->bias.data[i];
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

    /* 重みとバイアス */
    Parameter params;

    /* それらの勾配 */
    Parameter grads;
    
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
    Matrix* pW = &pLinear->params.weight;

    for(int r = 0; r < pW->rows; r++)
        for(int c = 0; c < pW->cols; c++)
            matrix_set(
                pW, 
                r, 
                c, 
                xavier_init(pW->cols, pW->rows)
            );
}


/* Linear Forward */
void linear_forward_impl(Layer* pLayer, const Vector* pX, Vector* pY)
{
    /* キャスト */
    Linear* pLinear = (Linear*)pLayer;

    /* y = Wx */
    matrix_mul_vector(&pLinear->params.weight, pX, pY);

    /* y = Wx + b */
    for(int i = 0; i < pY->size; i++)
        pY->data[i] += pLinear->params.bias.data[i];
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
    for(int r = 0; r < pLinear->grads.weight.rows; r++)
        for(int c = 0; c < pLinear->grads.weight.cols; c++)
            matrix_set(
                &pLinear->grads.weight,
                r, 
                c, 
                pDy->data[r] * pX->data[c]
            );

    /* バイアスの勾配 */
    vector_copy(&pLinear->grads.bias, pDy);

    /* 入力の勾配 */
    matrix_transpose_mul_vector(&pLinear->params.weight, pDy, pDx);

    /* 使用しない引数 */
    (void)pY;
}


/* Linear Update */
void linear_update_impl(Layer* pLayer, double lr)
{
    /* キャスト */
    Linear* pLinear = (Linear*)pLayer;

    /* 重み更新 */
    for(int r = 0; r <pLinear->params.weight.rows; r++)
        for(int c = 0; c < pLinear->params.weight.cols; c++)
            matrix_add(
                &pLinear->params.weight, 
                r, 
                c, 
                - lr * matrix_get(&pLinear->grads.weight, r, c)
            );

    /* バイアス更新 */
    for(int i = 0; i <pLinear->params.bias.size; i++)
        pLinear->params.bias.data[i] -= lr * pLinear->grads.bias.data[i];
}


/* Linearのメモリ解放 */
void linear_destroy_impl(Layer* pLayer)
{
    /* キャスト */
    Linear* pLinear = (Linear*)pLayer;

    /* メモリ解放 */
    parameter_destroy(&pLinear->params);
    parameter_destroy(&pLinear->grads);
}


/* Linear生成 */
int linear_create(Linear* pLinear, int inputSize, int outputSize)
{
    /* まず空の状態にする */
    *pLinear = (Linear){0};

    /* サイズの検証 */
    if (inputSize <= 0 || outputSize <= 0)
    {
        fprintf(stderr, "linear_create: Invalid size.\n");
        return -1;
    }

    /* 基底Layerの設定 */
    pLinear->base.forward = linear_forward_impl;
    pLinear->base.backward = linear_backward_impl;
    pLinear->base.update = linear_update_impl;
    pLinear->base.destroy = linear_destroy_impl;

    pLinear->base.input_size = inputSize;
    pLinear->base.output_size = outputSize;

    /* 重みとバイアス */
    if (parameter_create(&pLinear->params, outputSize, inputSize) != 0)
        goto error;

    /* それらの勾配 */
    if (parameter_create(&pLinear->grads, outputSize, inputSize) != 0)
        goto error;

    return 0;

error:
    linear_destroy_impl(&pLinear->base);
    *pLinear = (Linear){0};
    return -1;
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


/* Sequential Forward */
void sequential_forward(Sequential* pSeq, const Vector* pX, Vector* pY)
{
    /* 最初の層の入力 */
    vector_copy(&pSeq->outputs[0], pX);

    /* 各層の順伝搬処理 */
    for (int i = 0; i < pSeq->layer_count; i++)
        pSeq->layers[i]->forward(pSeq->layers[i], &pSeq->outputs[i], &pSeq->outputs[i + 1]);

    /* 最後の層の出力をコピー */
    vector_copy(pY, &pSeq->outputs[pSeq->layer_count]);
}


/* Sequential Backward */
void sequential_backward(Sequential* pSeq, const Vector* pDy, Vector* pDx)
{
    /* 層の数 */
    int layerCount = pSeq->layer_count;

    /* 最終出力に対する勾配を保存 */
    vector_copy(&pSeq->gradients[layerCount], pDy);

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
    vector_copy(pDx, &pSeq->gradients[0]);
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
    if (pSeq == NULL)
        return;

    if (pSeq->outputs != NULL)
    {
        for (int i = 0; i < pSeq->layer_count + 1; i++)
            vector_destroy(&pSeq->outputs[i]);

        free(pSeq->outputs);
        pSeq->outputs = NULL;
    }

    if (pSeq->gradients != NULL)
    {
        for (int i = 0; i < pSeq->layer_count + 1; i++)
            vector_destroy(&pSeq->gradients[i]);

        free(pSeq->gradients);
        pSeq->gradients = NULL;
    }

    free(pSeq->layers);
    pSeq->layers = NULL;

    pSeq->layer_count = 0;
}


/* Sequential生成 */
int sequential_create(
    Sequential* pSeq,
    Layer** layers,
    int layerCount
)
{
    /* まず空の状態にする */
    *pSeq = (Sequential){0};

    /* 引数の検証 */
    if (layers == NULL || layerCount <= 0)
    {
        fprintf(stderr, "sequential_create: Invalid argument.\n");
        return -1;
    }

    /* 各Layerの検証 */
    for (int i = 0; i < layerCount; i++)
    {
        if (layers[i] == NULL ||
            layers[i]->input_size <= 0 ||
            layers[i]->output_size <= 0)
        {
            fprintf(stderr, "sequential_create: Invalid layer.\n");
            return -1;
        }

        if (i > 0 &&
            layers[i - 1]->output_size != layers[i]->input_size)
        {
            fprintf(stderr, "sequential_create: Layer sizes do not match.\n");
            return -1;
        }
    }

    pSeq->layer_count = layerCount;

    /* Layer配列 */
    pSeq->layers = calloc((size_t)layerCount, sizeof(Layer*));
    if (pSeq->layers == NULL)
        goto error;

    /* 出力配列 */
    pSeq->outputs = calloc((size_t)layerCount + 1, sizeof(Vector));
    if (pSeq->outputs == NULL)
        goto error;

    /* 勾配配列 */
    pSeq->gradients = calloc((size_t)layerCount + 1, sizeof(Vector));
    if (pSeq->gradients == NULL)
        goto error;

    /* Layerのポインタをコピー */
    for (int i = 0; i < layerCount; i++)
        pSeq->layers[i] = layers[i];

    /* ネットワークの入力とその勾配 */
    if (vector_create(
        &pSeq->outputs[0],
        layers[0]->input_size) != 0)
        goto error;

    if (vector_create(
        &pSeq->gradients[0],
        layers[0]->input_size) != 0)
        goto error;

    /* 各Layerの出力とその勾配 */
    for (int i = 0; i < layerCount; i++)
    {
        if (vector_create(
            &pSeq->outputs[i + 1],
            layers[i]->output_size) != 0)
            goto error;

        if (vector_create(
            &pSeq->gradients[i + 1],
            layers[i]->output_size) != 0)
            goto error;
    }

    return 0;

error:
    sequential_destroy(pSeq);
    *pSeq = (Sequential){0};
    fprintf(stderr, "sequential_create: Initialization failed.\n");
    return -1;
}

/* ===== Training / Result  ===== */

void train(Sequential* pSeq, const Matrix* pX,
    const Matrix* pT, double lr, int epoch)
{
    int outputSize =
        pSeq->layers[pSeq->layer_count - 1]->output_size;

    Vector y = {0};
    Vector dy = {0};
    Vector dx = {0};

    if (vector_create(&y, outputSize) != 0)
        goto error;

    if (vector_create(&dy, outputSize) != 0)
        goto error;

    if (vector_create(&dx, pX->cols) != 0)
        goto error;

    for (int e = 0; e < epoch; e++)
    {
        for (int r = 0; r < pX->rows; r++)
        {
            Vector input = {0};
            Vector target = {0};

            if (matrix_get_row(pX, r, &input) != 0)
                goto error_row;

            if (matrix_get_row(pT, r, &target) != 0)
                goto error_row;

            sequential_forward(pSeq, &input, &y);
            sse_derivative(&y, &target, &dy);
            sequential_backward(pSeq, &dy, &dx);
            sequential_update(pSeq, lr);

            vector_destroy(&input);
            vector_destroy(&target);
            continue;

        error_row:
            vector_destroy(&input);
            vector_destroy(&target);
            goto error;
        }
    }

    vector_destroy(&y);
    vector_destroy(&dy);
    vector_destroy(&dx);
    return;

error:
    vector_destroy(&y);
    vector_destroy(&dy);
    vector_destroy(&dx);
    fprintf(stderr, "train: Initialization or allocation failed.\n");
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
    int outputSize =
        pSeq->layers[pSeq->layer_count - 1]->output_size;

    Vector y = {0};

    if (vector_create(&y, outputSize) != 0)
        return;

    for (int r = 0; r < pX->rows; r++)
    {
        Vector input = {0};
        Vector target = {0};

        if (matrix_get_row(pX, r, &input) != 0)
            goto error_row;

        if (matrix_get_row(pT, r, &target) != 0)
            goto error_row;

        sequential_forward(pSeq, &input, &y);

        vector_print(&input);
        printf(" -> ");
        vector_print(&y);

        printf("  target = ");
        vector_print(&target);
        printf("\n");

        vector_destroy(&input);
        vector_destroy(&target);
        continue;

    error_row:
        vector_destroy(&input);
        vector_destroy(&target);
        break;
    }

    vector_destroy(&y);
    return;
}

/* ===== main ===== */

int main(void)
{
    srand(1);

    double dataX[][2] = {
        {0, 0}, {0, 1}, {1, 0}, {1, 1}
    };

    double dataT[][1] = {
        {0}, {1}, {1}, {0}
    };

    Matrix x = {0};
    Matrix t = {0};

    Linear linear1 = {0};
    Linear linear2 = {0};

    Sequential seq = {0};

    /* Matrix生成 */
    if (matrix_create(&x, 4, 2) != 0)
        goto error;

    if (matrix_create(&t, 4, 1) != 0)
        goto error;

    /* 教師データ設定 */
    for (int r = 0; r < x.rows; r++)
        for (int c = 0; c < x.cols; c++)
            matrix_set(&x, r, c, dataX[r][c]);

    for (int r = 0; r < t.rows; r++)
        for (int c = 0; c < t.cols; c++)
            matrix_set(&t, r, c, dataT[r][c]);

    int hiddenSize = 3;

    /* Linear生成 */
    if (linear_create(&linear1, 2, hiddenSize) != 0)
        goto error;

    if (linear_create(&linear2, hiddenSize, 1) != 0)
        goto error;

    linear_randomize(&linear1);
    linear_randomize(&linear2);

    /* Activation */
    Activation activation1 =
        activation_create(hiddenSize, sigmoid, sigmoid_backward);

    Activation activation2 =
        activation_create(1, sigmoid, sigmoid_backward);

    Layer* layers[] = {
        &linear1.base,
        &activation1.base,
        &linear2.base,
        &activation2.base
    };

    /* Sequential生成 */
    if (sequential_create(
        &seq,
        layers,
        (int)(sizeof(layers) / sizeof(layers[0]))) != 0)
        goto error;

    /* 学習 */
    double lr = 0.5;
    int epoch = 2000;

    train(&seq, &x, &t, lr, epoch);

    /* 結果表示 */
    printf("=== Result ===\n");
    show_result(&seq, &x, &t);

    /* メモリ解放 */
    sequential_destroy(&seq);

    linear1.base.destroy(&linear1.base);
    linear2.base.destroy(&linear2.base);

    matrix_destroy(&x);
    matrix_destroy(&t);

    return 0;

error:
    sequential_destroy(&seq);

    linear1.base.destroy(&linear1.base);
    linear2.base.destroy(&linear2.base);

    matrix_destroy(&x);
    matrix_destroy(&t);

    fprintf(stderr, "main: Initialization failed.\n");
    return -1;
}
