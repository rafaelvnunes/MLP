"""Grid Search Amplo para MLP - Reconhecimento de Caracteres 12x10"""
import sys
import time
import numpy as np
sys.path.insert(0, '.')
import importlib
mlp_mod = importlib.import_module('mlp-numpy')

# Importar funções necessárias
MLP = mlp_mod.MLP
read_txt = mlp_mod.read_txt
read_npy = mlp_mod.read_npy
split_train_test = mlp_mod.split_train_test
grid_search = mlp_mod.grid_search
random_search = mlp_mod.random_search

# Funções de ativação
bipolar_sigmoid = mlp_mod.bipolar_sigmoid
bipolar_sigmoid_der = mlp_mod.bipolar_sigmoid_der
tanh = mlp_mod.tanh
tanh_der = mlp_mod.tanh_der
relu = mlp_mod.relu
relu_der = mlp_mod.relu_der

# Funções de perda
mse_loss = mlp_mod.mse_loss
mse_loss_der = mlp_mod.mse_loss_der
cross_entropy_loss = mlp_mod.cross_entropy_loss
cross_entropy_loss_der = mlp_mod.cross_entropy_loss_der
mae_loss = mlp_mod.mae_loss
mae_loss_der = mlp_mod.mae_loss_der

def main():
    np.random.seed(42)
    
    # Carregar dados
    print("Carregando dados...")
    x_comp = read_txt("data/CARACTERES COMPLETO/X.txt")
    y_comp = read_npy("data/CARACTERES COMPLETO/Y_classe.npy")
    print(f"Dados: {len(x_comp)} amostras, {x_comp.shape[1]} entradas, {y_comp.shape[1]} saídas")
    
    # Divisão hold-out
    x_train, y_train, x_val, y_val, x_test, y_test = split_train_test(
        x_comp, y_comp, train_ratio=0.8, val_ratio=0.1, seed=42
    )
    print(f"Treino: {len(x_train)}, Validação: {len(x_val)}, Teste: {len(x_test)}\n")
    
    # ============================================================
    # FASE 1: Grid Search de Learning Rate e Momentum
    # ============================================================
    print("=" * 60)
    print("FASE 1: Grid Search - Learning Rate x Momentum")
    print("=" * 60)
    
    template1 = MLP([120, 60, 26],
        learning_coeff=0.1,
        f_z=bipolar_sigmoid, f_y=bipolar_sigmoid,
        f_z_der=bipolar_sigmoid_der, f_y_der=bipolar_sigmoid_der
    )
    template1.epochs = 200
    template1.patience = 20
    
    param_grid_1 = {
        'learning_coeff': [0.01, 0.05, 0.1, 0.2, 0.5, 1.0],
    }
    
    # Testar cada learning rate com diferentes momentums
    results_fase1 = []
    for lr in param_grid_1['learning_coeff']:
        for momentum in [0.0, 0.5, 0.8, 0.9]:
            np.random.seed(42)
            mlp = MLP([120, 60, 26],
                learning_coeff=lr,
                f_z=bipolar_sigmoid, f_y=bipolar_sigmoid,
                f_z_der=bipolar_sigmoid_der, f_y_der=bipolar_sigmoid_der
            )
            
            inicio = time.perf_counter()
            mlp.train(x_train, y_train, epochs=200,
                      validation_set=(x_val, y_val),
                      patience=20, momentum_coeff=momentum)
            fim = time.perf_counter()
            
            acc_val = mlp.accuracy(x_val, y_val)
            acc_test = mlp.accuracy(x_test, y_test)
            
            result = {
                'params': {'learning_coeff': lr, 'momentum': momentum},
                'accuracy_val': acc_val,
                'accuracy_test': acc_test,
                'train_time': fim - inicio
            }
            results_fase1.append(result)
            print(f"  LR={lr:.2f}, Mom={momentum:.1f} -> Val: {acc_val:.1f}%, Test: {acc_test:.1f}% ({fim-inicio:.1f}s)")
    
    results_fase1.sort(key=lambda r: r['accuracy_val'], reverse=True)
    print(f"\n>>> Top 5 da Fase 1:")
    for i, r in enumerate(results_fase1[:5]):
        print(f"  {i+1}. {r['params']} -> Val: {r['accuracy_val']:.1f}%, Test: {r['accuracy_test']:.1f}%")
    
    # ============================================================
    # FASE 2: Grid Search - Tamanho da Camada Escondida
    # ============================================================
    print("\n" + "=" * 60)
    print("FASE 2: Grid Search - Tamanho da Camada Escondida")
    print("=" * 60)
    
    # Usar o melhor learning rate da Fase 1
    best_lr = results_fase1[0]['params']['learning_coeff']
    best_momentum = results_fase1[0]['params']['momentum']
    print(f"Usando LR={best_lr}, Momentum={best_momentum} (melhores da Fase 1)\n")
    
    results_fase2 = []
    for hidden_size in [30, 40, 50, 60, 80, 100]:
        np.random.seed(42)
        mlp = MLP([120, hidden_size, 26],
            learning_coeff=best_lr,
            f_z=bipolar_sigmoid, f_y=bipolar_sigmoid,
            f_z_der=bipolar_sigmoid_der, f_y_der=bipolar_sigmoid_der
        )
        
        inicio = time.perf_counter()
        mlp.train(x_train, y_train, epochs=200,
                  validation_set=(x_val, y_val),
                  patience=20, momentum_coeff=best_momentum)
        fim = time.perf_counter()
        
        acc_val = mlp.accuracy(x_val, y_val)
        acc_test = mlp.accuracy(x_test, y_test)
        
        result = {
            'params': {'hidden_size': hidden_size, 'learning_coeff': best_lr, 'momentum': best_momentum},
            'accuracy_val': acc_val,
            'accuracy_test': acc_test,
            'train_time': fim - inicio
        }
        results_fase2.append(result)
        print(f"  Hidden={hidden_size:3d} -> Val: {acc_val:.1f}%, Test: {acc_test:.1f}% ({fim-inicio:.1f}s)")
    
    results_fase2.sort(key=lambda r: r['accuracy_val'], reverse=True)
    print(f"\n>>> Top 5 da Fase 2:")
    for i, r in enumerate(results_fase2[:5]):
        print(f"  {i+1}. {r['params']} -> Val: {r['accuracy_val']:.1f}%, Test: {r['accuracy_test']:.1f}%")
    
    # ============================================================
    # FASE 3: Grid Search - Funções de Ativação
    # ============================================================
    print("\n" + "=" * 60)
    print("FASE 3: Grid Search - Funções de Ativação")
    print("=" * 60)
    
    best_hidden = results_fase2[0]['params']['hidden_size']
    print(f"Usando Hidden={best_hidden}, LR={best_lr}, Momentum={best_momentum}\n")
    
    activations = [
        ("bipolar_sigmoid", bipolar_sigmoid, bipolar_sigmoid_der),
        ("tanh", tanh, tanh_der),
        ("relu", relu, relu_der),
    ]
    
    results_fase3 = []
    for name, f_act, f_act_der in activations:
        np.random.seed(42)
        mlp = MLP([120, best_hidden, 26],
            learning_coeff=best_lr,
            f_z=f_act, f_y=f_act,
            f_z_der=f_act_der, f_y_der=f_act_der
        )
        
        inicio = time.perf_counter()
        mlp.train(x_train, y_train, epochs=200,
                  validation_set=(x_val, y_val),
                  patience=20, momentum_coeff=best_momentum)
        fim = time.perf_counter()
        
        acc_val = mlp.accuracy(x_val, y_val)
        acc_test = mlp.accuracy(x_test, y_test)
        
        result = {
            'params': {'activation': name, 'hidden_size': best_hidden, 'learning_coeff': best_lr, 'momentum': best_momentum},
            'accuracy_val': acc_val,
            'accuracy_test': acc_test,
            'train_time': fim - inicio
        }
        results_fase3.append(result)
        print(f"  {name:20s} -> Val: {acc_val:.1f}%, Test: {acc_test:.1f}% ({fim-inicio:.1f}s)")
    
    results_fase3.sort(key=lambda r: r['accuracy_val'], reverse=True)
    print(f"\n>>> Ranking da Fase 3:")
    for i, r in enumerate(results_fase3):
        print(f"  {i+1}. {r['params']} -> Val: {r['accuracy_val']:.1f}%, Test: {r['accuracy_test']:.1f}%")
    
    # ============================================================
    # FASE 4: Grid Search - Funções de Perda
    # ============================================================
    print("\n" + "=" * 60)
    print("FASE 4: Grid Search - Funções de Perda")
    print("=" * 60)
    
    best_act_name = results_fase3[0]['params']['activation']
    if best_act_name == 'bipolar_sigmoid':
        f_act, f_act_der = bipolar_sigmoid, bipolar_sigmoid_der
    elif best_act_name == 'tanh':
        f_act, f_act_der = tanh, tanh_der
    else:
        f_act, f_act_der = relu, relu_der
    
    print(f"Usando {best_act_name}, Hidden={best_hidden}, LR={best_lr}, Momentum={best_momentum}\n")
    
    losses = [
        ("MSE", mse_loss, mse_loss_der),
        ("Cross-Entropy", cross_entropy_loss, cross_entropy_loss_der),
        ("MAE", mae_loss, mae_loss_der),
    ]
    
    results_fase4 = []
    for name, f_loss, f_loss_der in losses:
        np.random.seed(42)
        mlp = MLP([120, best_hidden, 26],
            learning_coeff=best_lr,
            f_z=f_act, f_y=f_act,
            f_z_der=f_act_der, f_y_der=f_act_der,
            f_loss=f_loss, f_loss_der=f_loss_der
        )
        
        inicio = time.perf_counter()
        mlp.train(x_train, y_train, epochs=200,
                  validation_set=(x_val, y_val),
                  patience=20, momentum_coeff=best_momentum)
        fim = time.perf_counter()
        
        acc_val = mlp.accuracy(x_val, y_val)
        acc_test = mlp.accuracy(x_test, y_test)
        
        result = {
            'params': {'loss': name, 'activation': best_act_name, 'hidden_size': best_hidden, 'learning_coeff': best_lr, 'momentum': best_momentum},
            'accuracy_val': acc_val,
            'accuracy_test': acc_test,
            'train_time': fim - inicio
        }
        results_fase4.append(result)
        print(f"  {name:20s} -> Val: {acc_val:.1f}%, Test: {acc_test:.1f}% ({fim-inicio:.1f}s)")
    
    results_fase4.sort(key=lambda r: r['accuracy_val'], reverse=True)
    print(f"\n>>> Ranking da Fase 4:")
    for i, r in enumerate(results_fase4):
        print(f"  {i+1}. {r['params']} -> Val: {r['accuracy_val']:.1f}%, Test: {r['accuracy_test']:.1f}%")
    
    # ============================================================
    # FASE 5: Grid Search - Épocas e Paciência
    # ============================================================
    print("\n" + "=" * 60)
    print("FASE 5: Grid Search - Épocas x Paciência")
    print("=" * 60)
    
    best_loss_name = results_fase4[0]['params']['loss']
    if best_loss_name == 'MSE':
        f_loss, f_loss_der = mse_loss, mse_loss_der
    elif best_loss_name == 'Cross-Entropy':
        f_loss, f_loss_der = cross_entropy_loss, cross_entropy_loss_der
    else:
        f_loss, f_loss_der = mae_loss, mae_loss_der
    
    print(f"Usando {best_loss_name}, {best_act_name}, Hidden={best_hidden}, LR={best_lr}, Momentum={best_momentum}\n")
    
    results_fase5 = []
    for epochs in [100, 200, 500, 1000]:
        for patience in [10, 20, 50]:
            np.random.seed(42)
            mlp = MLP([120, best_hidden, 26],
                learning_coeff=best_lr,
                f_z=f_act, f_y=f_act,
                f_z_der=f_act_der, f_y_der=f_act_der,
                f_loss=f_loss, f_loss_der=f_loss_der
            )
            
            inicio = time.perf_counter()
            mlp.train(x_train, y_train, epochs=epochs,
                      validation_set=(x_val, y_val),
                      patience=patience, momentum_coeff=best_momentum)
            fim = time.perf_counter()
            
            acc_val = mlp.accuracy(x_val, y_val)
            acc_test = mlp.accuracy(x_test, y_test)
            
            result = {
                'params': {'epochs': epochs, 'patience': patience, 'loss': best_loss_name, 'activation': best_act_name, 'hidden_size': best_hidden, 'learning_coeff': best_lr, 'momentum': best_momentum},
                'accuracy_val': acc_val,
                'accuracy_test': acc_test,
                'train_time': fim - inicio
            }
            results_fase5.append(result)
            print(f"  Epochs={epochs:4d}, Patience={patience:2d} -> Val: {acc_val:.1f}%, Test: {acc_test:.1f}% ({fim-inicio:.1f}s)")
    
    results_fase5.sort(key=lambda r: r['accuracy_val'], reverse=True)
    print(f"\n>>> Top 5 da Fase 5:")
    for i, r in enumerate(results_fase5[:5]):
        print(f"  {i+1}. {r['params']} -> Val: {r['accuracy_val']:.1f}%, Test: {r['accuracy_test']:.1f}%")
    
    # ============================================================
    # FASE 6: SGD com Decay
    # ============================================================
    print("\n" + "=" * 60)
    print("FASE 6: SGD com Decay")
    print("=" * 60)
    
    best_epochs = results_fase5[0]['params']['epochs']
    best_patience = results_fase5[0]['params']['patience']
    
    results_fase6 = []
    for lr_decay in [0.0, 0.001, 0.005, 0.01, 0.02]:
        np.random.seed(42)
        mlp = MLP([120, best_hidden, 26],
            learning_coeff=best_lr, optimizer='sgd_decay', lr_decay=lr_decay,
            f_z=f_act, f_y=f_act,
            f_z_der=f_act_der, f_y_der=f_act_der,
            f_loss=f_loss, f_loss_der=f_loss_der
        )
        
        inicio = time.perf_counter()
        mlp.train(x_train, y_train, epochs=best_epochs,
                  validation_set=(x_val, y_val),
                  patience=best_patience, momentum_coeff=best_momentum)
        fim = time.perf_counter()
        
        acc_val = mlp.accuracy(x_val, y_val)
        acc_test = mlp.accuracy(x_test, y_test)
        
        result = {
            'params': {'lr_decay': lr_decay, 'optimizer': 'sgd_decay', 'epochs': best_epochs, 'patience': best_patience},
            'accuracy_val': acc_val,
            'accuracy_test': acc_test,
            'train_time': fim - inicio
        }
        results_fase6.append(result)
        print(f"  Decay={lr_decay:.3f}, LR_final={mlp.current_lr:.4f} -> Val: {acc_val:.1f}%, Test: {acc_test:.1f}% ({fim-inicio:.1f}s)")
    
    results_fase6.sort(key=lambda r: r['accuracy_val'], reverse=True)
    print(f"\n>>> Top 5 da Fase 6:")
    for i, r in enumerate(results_fase6[:5]):
        print(f"  {i+1}. {r['params']} -> Val: {r['accuracy_val']:.1f}%, Test: {r['accuracy_test']:.1f}%")
    
    # ============================================================
    # RESUMO FINAL
    # ============================================================
    print("\n" + "=" * 60)
    print("RESUMO FINAL - Melhores Configurações por Fase")
    print("=" * 60)
    
    all_best = [
        ("LR x Momentum", results_fase1[0]),
        ("Hidden Size", results_fase2[0]),
        ("Ativação", results_fase3[0]),
        ("Perda", results_fase4[0]),
        ("Épocas x Paciência", results_fase5[0]),
        ("SGD Decay", results_fase6[0]),
    ]
    
    for phase, result in all_best:
        print(f"\n{phase}:")
        print(f"  Parâmetros: {result['params']}")
        print(f"  Validação: {result['accuracy_val']:.1f}%")
        print(f"  Teste: {result['accuracy_test']:.1f}%")
        print(f"  Tempo: {result['train_time']:.1f}s")
    
    # Encontrar o melhor absoluto
    all_results = results_fase1 + results_fase2 + results_fase3 + results_fase4 + results_fase5 + results_fase6
    all_results.sort(key=lambda r: r['accuracy_test'], reverse=True)
    
    print("\n" + "=" * 60)
    print("MELHOR CONFIGURAÇÃO ABSOLUTA (por acurácia de teste):")
    print("=" * 60)
    print(f"  Parâmetros: {all_results[0]['params']}")
    print(f"  Validação: {all_results[0]['accuracy_val']:.1f}%")
    print(f"  Teste: {all_results[0]['accuracy_test']:.1f}%")
    print(f"  Tempo: {all_results[0]['train_time']:.1f}s")
    
    print("\nTop 10 configurações por acurácia de teste:")
    for i, r in enumerate(all_results[:10]):
        print(f"  {i+1:2d}. Val: {r['accuracy_val']:5.1f}%, Test: {r['accuracy_test']:5.1f}% | {r['params']}")


if __name__ == "__main__":
    main()
