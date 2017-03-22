After reading some research papers regarding Parallelization of GBRT, Decision Tree Induction and having a look at the issue [#3628](https://github.com/scikit-learn/scikit-learn/issues/3628) I got an idea regarding the demand of the project.

# Major Tasks :-

## 1. Multiclass Parallelization

The first major task of the project would be to add 'Multiclass Parallelization' for GBRT (Gradient Boosted Regression Trees). The mechanism would be the parallel induction of 'n_class' Decision Trees at each iteration of the Boosting process. This might be able to give us some speed up than the current mechanism.

## 2. Parallelization of Decision Tree Induction

1. This one has been implemented in XGBoost for Decision Tree Regression. They have used Column Sampling and Memory Blocks for storing freature data. The parallelization is used in the process of split-finding at each level of the tree. This is done by a special Master-worker algorithm at each level of the regression Tree.
[XGBoost](https://arxiv.org/pdf/1603.02754v1.pdf)

2. This approach has been taken up from, [Research Paper](http://www.cs.cornell.edu/~kilian/papers/fr819-tyreeA.pdf).
In this approach the training data is divided among the workers (parallelization). This can be done on the basis of features or samples or both. Enough literatute is available for both the partitioning methods.

3. This approach was mentioned here, [Research Work](http://zhanpengfang.github.io/418home.html).
This source mentions three algorithms for Decision Tree parallelization. Considering the third algorithm which has been stated as the most efficient one, the mechanism is as follows. In this approach, at each level of the Tree, we first enumerate the features and then the leaf nodes at that level. Due to this we can sort the instances (for a feature) once in the beginning and wont have to do it for each node.

4. [Research Paper](http://www.jmlr.org/papers/volume11/ben-haim10a/ben-haim10a.pdf).
This paper also proposed a new technique for decision tree classification. It states using Horizontal Parallelism (distributing samples), Vertical Parallelism (disrtibuting features) and Task Parallelism (distributing tree nodes) in different parts of tree induction to enable parallel induction.

I am not yet sure which one would be perfect for implementing in scikit-learn, I will need your expertise for deciding that. Also, I was wondering whether we would be needing different algorithms for Classification and Regresssion.

There is enough material available to us for the theoretical parts of the task. Implementing it would require good knowledge of the CART algorithm used in scikit-learn, which I am currently studying. Also, good knowldge of Cython is also necessary.

I also propose the following tasks which might benefit scikit-learn by improving the Decision Tree algorithm.

* Returning the Clasification rules to the user in some way. The user might want to know the Classification rules used by the Decision Tree. We can do this in many ways, like simply printing the rules, or returning them to the user in some way.

* Tree pruning methods. Considering the time available to us some basic method of Tree Pruning can be added in scikit-learn.

# Final task:-

Rigorous testing of the new optimizations and additional features to ensure a failsafe Decision Tree algorithm in scikit-learn. Also, Benchmarks covering all necessary requirements will be added. This will help us ensure that the algorithm developed is at par with its competetors.

# Conclusion:-

The above tasks will benefit the Decision Tree algorithm in many important ways. Most importantly parallelization will bring its efficiency to at par with other state-of-the-art algorithms like that of XGBoost, OpenCV etc.