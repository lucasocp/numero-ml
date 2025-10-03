from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

digitos = load_digits()

X_treino, X_teste, y_treino, y_teste = train_test_split(
digitos.data, digitos.target, test_size= 0.2, random_state=0
)

modelo = LogisticRegression(max_iter=1000)
modelo.fit(X_treino, y_treino)

pontuacao = modelo.score(X_teste, y_teste)
print(f"Acurácia: {pontuacao:.2f}")

indice = 0
plt.imshow(digitos.images[indice], cmap='gray')
plt.title(f"O modelo previu: {modelo.predict([digitos.data[indice]])[0]}")
plt.show()