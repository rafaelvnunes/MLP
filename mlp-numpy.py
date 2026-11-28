import csv
import time
import numpy as np

# =====================================================================
# Funções de Perda e Derivadas
# =====================================================================

def mse_loss(y_target, y_pred):
    """MSE Loss: L = 0.5 * mean((y_target - y_pred)^2)"""
    return 0.5 * np.mean((y_target - y_pred) ** 2)

def mse_loss_der(y_target, y_pred):
    """Derivada do MSE em relação a y_pred: dL/dy = -(y_target - y_pred) = (y_pred - y_target)
    Nota: O backprop original usava (y_target - y) * f'(net).
    Para manter compatibilidade, retornamos (y_target - y_pred) que é o termo de erro."""
    return (y_target - y_pred)

def cross_entropy_loss(y_target, y_pred):
    """Cross-Entropy Loss para classificação multiclasse.
    Espera y_pred em (0, 1) e y_target one-hot."""
    eps = 1e-15
    y_pred = np.clip(y_pred, eps, 1.0 - eps)
    return -np.sum(y_target * np.log(y_pred))

def cross_entropy_loss_der(y_target, y_pred):
    """Derivada da Cross-Entropy em relação a y_pred.
    Para manter compatibilidade com o backprop (que espera o termo de erro positivo
    quando y_target > y_pred), retornamos: y_target / y_pred - 1
    Equivalente a: -(y_target / y_pred - y_pred / y_pred) simplificado."""
    eps = 1e-15
    y_pred = np.clip(y_pred, eps, 1.0 - eps)
    return (y_target - y_pred) / y_pred

def mae_loss(y_target, y_pred):
    """MAE Loss: L = mean(|y_target - y_pred|)"""
    return np.mean(np.abs(y_target - y_pred))

def mae_loss_der(y_target, y_pred):
    """Derivada do MAE em relação a y_pred.
    Para manter compatibilidade com o backprop (termo de erro positivo
    quando y_target > y_pred), retornamos: -sign(y_pred - y_target) = sign(y_target - y_pred)"""
    return np.sign(y_target - y_pred)


class MLP:
	def __init__(self, layers, learning_coeff=0.1, f_z=None, f_y=None, f_z_der=None, f_y_der=None,
	             f_loss=None, f_loss_der=None, optimizer='sgd', lr_decay=0.0):
		"""
		layers: lista com o número de neurônios por camada.
		Ex: [120, 60, 26] -> 120 entradas, 60 ocultos, 26 saídas.
		f_loss: função de perda (default: mse_loss)
		f_loss_der: derivada da função de perda em relação a y_pred (default: mse_loss_der)
		optimizer: 'sgd' ou 'sgd_decay'
		lr_decay: taxa de decay do learning rate (usado apenas se optimizer='sgd_decay')
		"""
		# Matriz de pesos, entrada de neuronios para back propagation e delta para momentum
		self.W = []
		self.neurons_in = []
		self.previous_delta = []

		for i in range(1, len(layers)):
			n_neurons = layers[i]
			n_weights = layers[i-1]

			self.W.append(np.random.uniform(-1.5, 1.5, (n_neurons, n_weights + 1))) # w_1...n_p + w_0_p (bias)
			self.neurons_in.append(np.empty((n_neurons, n_weights + 1)))
			self.previous_delta.append(np.zeros((n_neurons, n_weights + 1))) # dw_1...n_p + dw_0_p (delta_bias)

		self.x_buf = np.ones(layers[0] + 1)
		self.z_buf = np.ones(layers[1] + 1)

		# hidden layer activation and derivative functions
		self.f_z, self.f_z_der = f_z, f_z_der
		# out layer activation and derivative functions
		self.f_y, self.f_y_der = f_y, f_y_der

		# Loss function (default: MSE)
		self.f_loss = f_loss if f_loss is not None else mse_loss
		self.f_loss_der = f_loss_der if f_loss_der is not None else mse_loss_der

		# Optimizer settings
		self.optimizer = optimizer
		self.lr_decay = lr_decay
		self.learning_coeff = learning_coeff
		self.current_lr = learning_coeff  # learning rate atual (pode decair)

	def feedforward(self, x):
		# Calcula entradas e ativacao dos neuronios da camada escondida
		self.x_buf[1:] = x
		z_in = np.dot(self.W[0], self.x_buf)
		self.neurons_in[0] = z_in
		z = self.f_z(z_in)

		# Calcula entradas e ativacao dos neuronios da camada de saida
		self.z_buf[1:] = z
		y_in = np.dot(self.W[1], self.z_buf)
		self.neurons_in[1] = y_in
		y = self.f_y(y_in)

		return z, y

	def backpropagation(self, z, y, y_target):
		# Usar a derivada da função de perda em vez de hardcodear (y_target - y)
		loss_grad = self.f_loss_der(y_target, y)
		delta_k = loss_grad * self.f_y_der(self.neurons_in[1])
		delta_j = np.dot(delta_k, self.W[1][:,1:]) * self.f_z_der(self.neurons_in[0])

		return delta_j, delta_k

	def weights_update(self, x, z, delta_j, delta_k, momentum_coeff):
		lr = self.current_lr  # usar o learning rate atual (pode ter decay)
		# out layer weight update (and bias via self.w[1, 0])
		dW = lr * np.outer(delta_k, self.z_buf) + momentum_coeff * self.previous_delta[1]
		self.W[1] += dW
		self.previous_delta[1] = dW

		# hidden layer weight update (and bias via self.w[0, 0])
		dV = lr * np.outer(delta_j, self.x_buf) + momentum_coeff * self.previous_delta[0]
		self.W[0] += dV
		self.previous_delta[0] = dV

	def update_learning_rate(self, epoch):
		"""Atualiza o learning rate conforme o otimizador escolhido."""
		if self.optimizer == 'sgd_decay' and self.lr_decay > 0:
			self.current_lr = self.learning_coeff / (1.0 + self.lr_decay * epoch)
		else:
			self.current_lr = self.learning_coeff

	def train(self, x, y, epochs, validation_set=None, patience=20, momentum_coeff=0.0):
		x = np.asarray(x, dtype=np.float64)
		y = np.asarray(y, dtype=np.float64)

		if validation_set is not None:
			x_val = np.asarray(validation_set[0], dtype=np.float64)
			y_val = np.asarray(validation_set[1], dtype=np.float64)
			min_loss = float("inf")
			min_state = (self.W[0].copy(), self.W[1].copy())
			epoch = 0

		for epoch_idx in range(epochs):
			# Atualizar learning rate conforme o otimizador
			self.update_learning_rate(epoch_idx)

			# Treinamento online (amostra por amostra, fiel a Fausett/Haykin)
			for i in range(len(x)):
				z_layer, y_layer = self.feedforward(x[i])
				delta_j, delta_k = self.backpropagation(z_layer, y_layer, y[i])
				self.weights_update(x[i], z_layer, delta_j, delta_k, momentum_coeff)

			if validation_set is not None:
				loss = self.loss_function(x_val, y_val)
				stop, min_loss, min_state, epoch = self.early_stop(
					loss, min_loss, min_state, epoch, patience
				)
				if stop:
					break

	def test(self, x):
		# Processa 1 amostra ou todo o dataset de teste de uma só vez!
		x_arr = np.asarray(x, dtype=np.float64)
		_, y = self.feedforward(x_arr)
		return y

	def loss_function(self, x, y):
		"""Perda média sobre todo o conjunto, usando a função de perda configurável."""
		sum_errs = 0
		n = len(x)
		for i in range(n):
			_, y_pred = self.feedforward(x[i])
			sum_errs = sum_errs + self.f_loss(y[i], y_pred)

		return sum_errs / n

	def accuracy(self, x, y):
		"""Acurácia de classificação sobre um conjunto de dados."""
		correct = 0
		n = len(x)
		for i in range(n):
			_, y_pred = self.feedforward(x[i])
			if np.argmax(y_pred) == np.argmax(y[i]):
				correct += 1
		return correct / n * 100.0

	def early_stop(self, loss, min_loss, min_state, curr_epoch, patience):
		if loss < min_loss:
			min_loss = loss
			min_state = (self.W[0].copy(), self.W[1].copy())
			return False, min_loss, min_state, 0

		curr_epoch += 1
		if curr_epoch >= patience:
			self.W[0], self.W[1] = min_state
			return True, min_loss, min_state, curr_epoch

		return False, min_loss, min_state, curr_epoch

	def cross_validate(self, x, y, k=5, epochs=100, patience=20, momentum_coeff=0.0, seed=None):
		"""Validação cruzada k-fold.
		Treina k vezes, cada vez com um fold diferente como validação.
		Retorna lista de dicionários com: fold, accuracy, loss, train_time.
		"""
		x = np.asarray(x, dtype=np.float64)
		y = np.asarray(y, dtype=np.float64)

		folds = k_fold_splits(len(x), k=k, seed=seed)
		results = []

		for fold_idx, (train_idx, val_idx) in enumerate(folds):
			# Salvar pesos atuais
			orig_W = [w.copy() for w in self.W]

			x_train, y_train = x[train_idx], y[train_idx]
			x_val, y_val = x[val_idx], y[val_idx]

			inicio = time.perf_counter()
			self.train(x_train, y_train, epochs=epochs,
			           validation_set=(x_val, y_val),
			           patience=patience, momentum_coeff=momentum_coeff)
			fim = time.perf_counter()

			acc = self.accuracy(x_val, y_val)
			loss = self.loss_function(x_val, y_val)

			results.append({
				'fold': fold_idx + 1,
				'accuracy': acc,
				'loss': loss,
				'train_time': fim - inicio
			})

			# Restaurar pesos originais para o próximo fold
			self.W = orig_W

		return results


# =====================================================================
# Funções de Ativação e Derivadas Vetorizadas (recebem sempre x)
# =====================================================================

# Bipolar Sigmoid
def bipolar_sigmoid(x):
	return np.tanh(0.5 * np.clip(x, -500.0, 500.0))

def bipolar_sigmoid_der(x):
	f = np.tanh(0.5 * np.clip(x, -500.0, 500.0))
	return 0.5 * (1.0 - f * f)

# ReLU
def relu(x):
	return np.maximum(0.0, x)

def relu_der(x):
	return (x >= 0.0).astype(np.float64)

# Softsign
def softsign(x):
	return x / (1.0 + np.abs(x))

def softsign_der(x):
	denom = 1.0 + np.abs(x)
	return 1.0 / (denom * denom)

# Swish
def swish(x):
	x_clip = np.clip(x, -500.0, 500.0)
	sigma = 1.0 / (1.0 + np.exp(-x_clip))
	return x * sigma

def swish_der(x):
	x_clip = np.clip(x, -500.0, 500.0)
	sigma = 1.0 / (1.0 + np.exp(-x_clip))
	f = x * sigma
	return f + sigma * (1.0 - f)

# Tanh
def tanh(x):
	return np.tanh(np.clip(x, -500.0, 500.0))

def tanh_der(x):
	f = np.tanh(np.clip(x, -500.0, 500.0))
	return 1.0 - f * f

# Tanhshrink
def tanhshrink(x):
	return x - np.tanh(np.clip(x, -500.0, 500.0))

def tanhshrink_der(x):
	f = np.tanh(np.clip(x, -500.0, 500.0))
	return f * f


# =====================================================================
# Busca de Hiperparâmetros
# =====================================================================

def _create_mlp_from_template(template, params):
    """Cria uma nova instância MLP a partir de um template, sobrescrevendo parâmetros."""
    import copy
    new_mlp = copy.deepcopy(template)
    for key, value in params.items():
        setattr(new_mlp, key, value)
    return new_mlp


def grid_search(mlp_template, param_grid, x, y, split_ratios=(0.8, 0.1, 0.1),
                momentum_coeff=0.0, seed=42):
    """Busca exaustiva em grid de hiperparâmetros.
    
    mlp_template: instância MLP com os parâmetros base
    param_grid: dicionário com listas de valores, ex: {'learning_coeff': [0.1, 0.5], 'hidden_size': [30, 60]}
    x, y: dados completos (serão divididos automaticamente)
    split_ratios: (train_ratio, val_ratio, test_ratio)
    Retorna: lista ordenada por accuracy (decrescente) com resultados de cada combinação.
    """
    from itertools import product
    
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    
    # Dividir dados
    x_train, y_train, x_val, y_val, x_test, y_test = split_train_test(
        x, y, train_ratio=split_ratios[0], val_ratio=split_ratios[1], seed=seed
    )
    
    # Gerar todas as combinações
    keys = sorted(param_grid.keys())
    values = [param_grid[k] for k in keys]
    combinations = list(product(*values))
    
    results = []
    total = len(combinations)
    
    for combo_idx, combo in enumerate(combinations):
        params = dict(zip(keys, combo))
        
        # Criar nova instância MLP com os parâmetros
        new_mlp = _create_mlp_from_template(mlp_template, params)
        
        inicio = time.perf_counter()
        new_mlp.train(x_train, y_train, epochs=new_mlp.epochs if hasattr(new_mlp, 'epochs') else 100,
                      validation_set=(x_val, y_val),
                      patience=new_mlp.patience if hasattr(new_mlp, 'patience') else 20,
                      momentum_coeff=momentum_coeff)
        fim = time.perf_counter()
        
        acc_val = new_mlp.accuracy(x_val, y_val)
        loss_val = new_mlp.loss_function(x_val, y_val)
        acc_test = new_mlp.accuracy(x_test, y_test)
        loss_test = new_mlp.loss_function(x_test, y_test)
        
        result = {'params': params, 'accuracy_val': acc_val, 'loss_val': loss_val,
                  'accuracy_test': acc_test, 'loss_test': loss_test, 'train_time': fim - inicio}
        results.append(result)
        
        print(f"  [{combo_idx + 1}/{total}] {params} -> Val Acc: {acc_val:.2f}%, Test Acc: {acc_test:.2f}%")
    
    # Ordenar por accuracy de validação (decrescente)
    results.sort(key=lambda r: r['accuracy_val'], reverse=True)
    return results


def random_search(mlp_template, param_ranges, n_iter=50, x=None, y=None,
                  split_ratios=(0.8, 0.1, 0.1), momentum_coeff=0.0, seed=42):
    """Busca aleatória de hiperparâmetros.
    
    mlp_template: instância MLP com os parâmetros base
    param_ranges: dicionário com listas de valores possíveis
    n_iter: número de combinações aleatórias a testar
    x, y: dados completos (se None, usa hold-out interno)
    split_ratios: (train_ratio, val_ratio, test_ratio)
    Retorna: lista ordenada por accuracy (decrescente).
    """
    np.random.seed(seed)
    
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    
    x_train, y_train, x_val, y_val, x_test, y_test = split_train_test(
        x, y, train_ratio=split_ratios[0], val_ratio=split_ratios[1], seed=seed
    )
    
    keys = sorted(param_ranges.keys())
    results = []
    
    for i in range(n_iter):
        # Amostar aleatoriamente um valor para cada parâmetro
        params = {k: np.random.choice(v) for k, v in param_ranges.items()}
        
        new_mlp = _create_mlp_from_template(mlp_template, params)
        
        inicio = time.perf_counter()
        new_mlp.train(x_train, y_train, epochs=new_mlp.epochs if hasattr(new_mlp, 'epochs') else 100,
                      validation_set=(x_val, y_val),
                      patience=new_mlp.patience if hasattr(new_mlp, 'patience') else 20,
                      momentum_coeff=momentum_coeff)
        fim = time.perf_counter()
        
        acc_val = new_mlp.accuracy(x_val, y_val)
        loss_val = new_mlp.loss_function(x_val, y_val)
        acc_test = new_mlp.accuracy(x_test, y_test)
        loss_test = new_mlp.loss_function(x_test, y_test)
        
        result = {'params': params, 'accuracy_val': acc_val, 'loss_val': loss_val,
                  'accuracy_test': acc_test, 'loss_test': loss_test, 'train_time': fim - inicio}
        results.append(result)
        
        print(f"  [{i + 1}/{n_iter}] {params} -> Val Acc: {acc_val:.2f}%, Test Acc: {acc_test:.2f}%")
    
    results.sort(key=lambda r: r['accuracy_val'], reverse=True)
    return results


# =====================================================================
# Hold-out e Validação Cruzada
# =====================================================================

def split_train_test(data, labels, train_ratio=0.8, val_ratio=0.1, seed=None):
    """Divide os dados em treino, validação e teste.
    Retorna: (x_train, y_train, x_val, y_val, x_test, y_test)
    """
    if seed is not None:
        np.random.seed(seed)

    n = len(data)
    indices = np.random.permutation(n)

    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    x_train = data[train_idx]
    y_train = labels[train_idx]
    x_val = data[val_idx]
    y_val = labels[val_idx]
    x_test = data[test_idx]
    y_test = labels[test_idx]

    return x_train, y_train, x_val, y_val, x_test, y_test


def k_fold_splits(n_samples, k=5, seed=None):
    """Gera índices para k-fold cross-validation.
    Retorna lista de (train_idx, val_idx) para cada fold.
    """
    if seed is not None:
        np.random.seed(seed)

    indices = np.random.permutation(n_samples)
    fold_size = n_samples // k
    folds = []

    for i in range(k):
        val_start = i * fold_size
        val_end = val_start + fold_size if i < k - 1 else n_samples
        val_idx = indices[val_start:val_end]
        train_idx = np.concatenate([indices[:val_start], indices[val_end:]])
        folds.append((train_idx, val_idx))

    return folds


# =====================================================================
# Leitura de Arquivos
# =====================================================================

def read_csv(filepath="data.csv"):
	data_set = []
	with open(filepath, mode="r", newline="", encoding="utf-8-sig") as file:
		reader = csv.reader(file)
		for row in reader:
			if row:
				data_set.append([int(x) for x in row])
	return np.array(data_set, dtype=np.float64)

def read_txt(filepath="data.txt"):
	data_set = []
	with open(filepath, mode="r", newline="", encoding="utf-8-sig") as file:
		for line in file:
			if line.strip():
				data_set.append([int(x) for x in line.split(",") if x.strip()])
	return np.array(data_set, dtype=np.float64)

def read_npy(filepath="data.npy"):
	return np.load(filepath)


# =====================================================================
# Main
# =====================================================================

def main():
	np.random.seed(42)

	# 1. XOR Gate
	mlp_xor = MLP([2, 2, 1],
		learning_coeff=0.5,
		f_z=bipolar_sigmoid, f_y=bipolar_sigmoid,
		f_z_der=bipolar_sigmoid_der, f_y_der=bipolar_sigmoid_der
	)
	x_xor = [[1, 1], [1, 0], [0, 1], [0, 0]]
	y_xor = [[-1], [1], [1], [-1]]
	mlp_xor.train(x_xor, y_xor, epochs=200, momentum_coeff=0.8)

	print("--- XOR ---")
	for sample in x_xor:
		print(f"{sample} -> {mlp_xor.test(sample)}")

	# 2. Caracteres Fausett (7 classes: A, B, C, D, E, J, K)
	data_fausett = read_csv("data/caracteres-Fausett/caracteres-limpo.csv")
	x_fausett = data_fausett[:, :63]
	y_fausett = data_fausett[:, 63:]
	letters_fausett = ['A', 'B', 'C', 'D', 'E', 'J', 'K']

	mlp_fausett = MLP([63, 50, 7],
		learning_coeff=0.1,
		f_z=bipolar_sigmoid, f_y=bipolar_sigmoid,
		f_z_der=bipolar_sigmoid_der, f_y_der=bipolar_sigmoid_der
	)
	mlp_fausett.train(x_fausett, y_fausett, epochs=100, momentum_coeff=0.8)

	preds_fausett = np.empty((len(x_fausett), len(y_fausett[0])))
	for i in range(len(x_fausett)):
		preds_fausett[i] = mlp_fausett.test(x_fausett[i])
	acertos = np.sum(np.argmax(preds_fausett, axis=1) == np.argmax(y_fausett, axis=1))
	print(f"\n--- Fausett --- Acertos: {acertos}/{len(x_fausett)}")

	# 3. Caracteres Completo com hold-out (120 -> 60 -> 26)
	x_comp = read_txt("data/CARACTERES COMPLETO/X.txt")
	y_comp = read_npy("data/CARACTERES COMPLETO/Y_classe.npy")

	# Divisão hold-out: 80% treino, 10% validação, 10% teste
	x_train, y_train, x_val, y_val, x_test, y_test = split_train_test(
		x_comp, y_comp, train_ratio=0.8, val_ratio=0.1, seed=42
	)
	print(f"\n--- Hold-out --- Treino: {len(x_train)}, Validação: {len(x_val)}, Teste: {len(x_test)}")

	inicio = time.perf_counter()
	mlp_comp = MLP([120, 60, 26],
		learning_coeff=0.5,
		f_z=bipolar_sigmoid, f_y=bipolar_sigmoid,
		f_z_der=bipolar_sigmoid_der, f_y_der=bipolar_sigmoid_der
	)
	mlp_comp.train(x_train, y_train, epochs=1000,
	               validation_set=(x_val, y_val), patience=20, momentum_coeff=0.8)
	fim = time.perf_counter()

	acc_train = mlp_comp.accuracy(x_train, y_train)
	acc_val = mlp_comp.accuracy(x_val, y_val)
	acc_test = mlp_comp.accuracy(x_test, y_test)
	print(f"\n--- Caracteres Completo (com hold-out) ---")
	print(f"Tempo total: {fim - inicio:.2f} segundos")
	print(f"Acurácia Treino: {acc_train:.2f}% | Validação: {acc_val:.2f}% | Teste: {acc_test:.2f}%")

	# 4. Comparação de funções de perda
	print("\n--- Comparação de Funções de Perda ---")
	for loss_name, loss_fn, loss_der in [
		("MSE", mse_loss, mse_loss_der),
		("Cross-Entropy", cross_entropy_loss, cross_entropy_loss_der),
		("MAE", mae_loss, mae_loss_der),
	]:
		np.random.seed(42)
		mlp_loss = MLP([120, 60, 26],
			learning_coeff=0.5,
			f_z=bipolar_sigmoid, f_y=bipolar_sigmoid,
			f_z_der=bipolar_sigmoid_der, f_y_der=bipolar_sigmoid_der,
			f_loss=loss_fn, f_loss_der=loss_der
		)
		mlp_loss.train(x_train, y_train, epochs=200,
		               validation_set=(x_val, y_val), patience=20, momentum_coeff=0.8)
		acc = mlp_loss.accuracy(x_test, y_test)
		print(f"  {loss_name}: Acurácia Teste = {acc:.2f}%")

	# 5. SGD com Decay
	print("\n--- SGD com Decay ---")
	np.random.seed(42)
	mlp_decay = MLP([120, 60, 26],
		learning_coeff=0.5, optimizer='sgd_decay', lr_decay=0.005,
		f_z=bipolar_sigmoid, f_y=bipolar_sigmoid,
		f_z_der=bipolar_sigmoid_der, f_y_der=bipolar_sigmoid_der
	)
	mlp_decay.train(x_train, y_train, epochs=500,
	                validation_set=(x_val, y_val), patience=20, momentum_coeff=0.8)
	acc_decay = mlp_decay.accuracy(x_test, y_test)
	print(f"  LR final: {mlp_decay.current_lr:.4f} | Acurácia Teste: {acc_decay:.2f}%")

	# 6. Grid Search (espaço pequeno para demonstração)
	print("\n--- Grid Search (demonstração) ---")
	template = MLP([120, 60, 26],
		learning_coeff=0.5,
		f_z=bipolar_sigmoid, f_y=bipolar_sigmoid,
		f_z_der=bipolar_sigmoid_der, f_y_der=bipolar_sigmoid_der
	)
	template.epochs = 100
	template.patience = 15

	param_grid = {
		'learning_coeff': [0.1, 0.5],
	}
	results = grid_search(template, param_grid, x_comp, y_comp,
	                      split_ratios=(0.8, 0.1, 0.1),
	                      momentum_coeff=0.8, seed=42)
	print(f"  Melhor: {results[0]['params']} -> Val: {results[0]['accuracy_val']:.1f}%, Test: {results[0]['accuracy_test']:.1f}%")


if __name__ == "__main__":
	main()
