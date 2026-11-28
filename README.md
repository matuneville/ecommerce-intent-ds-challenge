## Desafío técnico Data Science

> [!IMPORTANT]
A continuación encontrará una serie de ejercicios diseñados para evaluar su aptitud técnica para resolver problemas que nos encontramos día a día. <b>Ningún ejercicio es eliminatorio</b>. La interpretación de steps y las soluciones propuestas se usan para calibrar su experiencia. Procure demostrar su stack tecnológico cada vez que pueda. Si algún ejercicio o paso en particular le da problemas, responda coloquialmente o con pseudocódigo cómo lo resolvería.

⚠️**ACLARACIONES**⚠️

* Sea prolijo y claro en la redacción de las soluciones. Use un formato de informe (puede ayudarse con Jupyter notebooks).
* Se tendrá en cuenta la legibilidad del código.
* De ser necesario, dejar asentado los supuestos utilizados por escrito en cada ejercicio.

## 1 - SQL

Para el siguiente ejercicio se tiene una base de datos que tiene el siguiente DER:

* Persona (id) puede tener muchas Tarjetas (se relaciona a través de `id_titular`)
* Una Compra siempre es realizada con una única tarjeta
* (EXTRA) La tabla Compra posee un histórico de más de 10 años y varias decenas de millones de registros por lo que las consultas a esta entidad pueden tardar varios minutos si no están correctamente optimizadas.

### sql-1) Query

Obtener los número de tarjeta que no tengan consumos en el último mes pero que pertenecen a personas que hayan comprado al menos un total de $5000 en el mes anterior en los rubros (FARMACIA y SUPERMERCADOS) en conjunto. (Si es posible, tener en cuenta el punto EXTRA mencionado previamente).

### sql-2) Explicar el resultado de la siguiente query

* ¿Qué se obtiene cómo resultado?
* ¿Quiénes son P1, P2 y P3?
* (EXTRA) Si supiera que la tabla `Persona` se carga completa todos los días del año, cada día teniendo una foto guardada con una valor distinto dentro de una variable llamada `partition_date`. Por ej: uno puede consultar todos los ids de la fecha 2021-05-27 o de la fecha que quiera. ¿Cambiaría algo la siguiente query si quisiera obtener el mismo resultado para la última fecha disponible?

```sql
SELECT P1.dni, COUNT(DISTINCT(P2.id))
FROM Persona P1
JOIN Persona P2 on P1.id_padre = P2.id
JOIN  Persona P3 on P2.id_padre = P3.id
WHERE  P3.sexo = 'MASCULINO'
GROUP BY  P1.dni
```

## 2 - Desafío Machine Learning

### Enunciado Parte Práctica

El ejercicio consiste en realizar una clasificación de intención de compra online. Para ello se dispondrá de un dataset **online_shoppers_intention.csv** el cual consta de **12.330** registros y **18** columnas. El target es la columna **Revenue**.

Para completar el desafío se deberá:

* Realizar un análisis exploratorio de los datos.
* Explicar la elección del algoritmo utilizado
* Explicar los resultados obtenidos (Métricas)
* Explicar cuáles son las variables que más afectan a la predicción.
* Contestar las siguientes preguntas: 
  * *¿El modelo final elegido es bueno? Justificar*
  * *¿Existe overfitting o underfitting?* 
