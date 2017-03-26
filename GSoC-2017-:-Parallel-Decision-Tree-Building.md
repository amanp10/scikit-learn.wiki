# About Me:

I am currently pursuing my B.Tech from Indian Institute of Technology, Varanasi. I am a keen software developer and not very new to the open source community. Python is my preferred language for software development, on which I have been working for the past 2 years. Previously, I have developed a social-networking based website, [URL](http://protected-tor-4410.herokuapp.com), using Python/Django and other languages/utilities. I have also worked on a Machine Learning based project for Movie Success Prediction, [URL](https://github.com/amanp10/MovieSuccessPrediction). I have basic knowledge of Cython as well.

### My GitHub Profile: [amanp10](https://www.github.com/amanp10)

# Contributions:

* [[MRG+1] Issue#5803 : Regression Test added #8112](https://github.com/scikit-learn/scikit-learn/pull/8112)
Fixes #5803: Regression Test for testing the functioning of `predict` for hard voting. Tests whether the fix for `np.bincount` by changing the datatype of `predictions` array to int works properly.

* [[MRG] Issue#6673:Make a wrapper around functions that score an individual feature #8038](https://github.com/scikit-learn/scikit-learn/pull/8038)
Fixes #6673: It adds a wrapper around scipy scoring functions like `spearmanr`, `pearsonr`, etc. to make it useful for feature selection algorithms like `SelectKBest`.

* [[MRG] Issue #7987: Embarrassingly parallel "n_restarts_optimizer" in GaussianProcessRegressor #7997](https://github.com/scikit-learn/scikit-learn/pull/7997)
Fixes #7987: It adds the Embarrassingly Parallel helper in GaussianProcessRegressor class. Though after lots of effort eventually it was found that it did not increase the efficiency. This was probably because GIL in Python.

# Abstract:

This project aims to parallelize the process of Decision Tree induction itself. This would be done by changing the very basic of the Decision Tree code in Cython. The motivation for this project is mainly to serve the purpose of parallelizing Gradient Boost (GBRT - Gradient Boosted Regression Trees) algorithm which uses an ensemble of Decision Trees, [See #3628](https://github.com/scikit-learn/scikit-learn/issues/3628). Proper Unit Tests, Doctests, Documentation (along with examples) are a must. Since this project involves parallelization, Benchmark tests will be added sufficiently. The Benchmarks would be added for some standard and some custom datasets.
Reference : ["A Streaming Parallel Decision Tree Algorithm" Yael Ben-Haim, Elad Tom-Tov](http://www.jmlr.org/papers/volume11/ben-haim10a/ben-haim10a.pdf).

# Framework:

This method would use the following three parallelization techniques ( from [Reference](http://www.jmlr.org/papers/volume11/ben-haim10a/ben-haim10a.pdf) ),

* Horizontal parallelism (Sample Parallelization) partitions the data so that different processors see different examples.
* Vertical parallelism (Feature Parallelization) enables different processors to see different attributes.
* Node parallelism distributes the tree nodes among the processors.

They will be used in the following ways,

* Parallelization would be used only if the number of samples or feature are greater than a pre-determined limit at any node of the tree.
* Towards the end of the tree when the sample size would be less, node parallelization would be used. If the number of samples is still large, node parallelization wont be used.

At a particular node, three situations may arise, considering the number of samples and features:
+ Number of features are more than some pre-determined limit.
+ Number of samples are more than some pre-determined limit.
+ Both of the above occur simultaneously. In that case sample parallelization would be chosen over feature parallelization.

# Tasks:

### Parallelization of Decision Tree induction from the core Cython level.
	
This task would include parallelizing several aspects of the Decision Tree induction at node splitting.

+ Parallelizing split finding among samples -
This task would disrtribute the samples among workers, then find the best split among them for a particular feature.

+ Parallelizing split finding among features -
This task would disrtribute the features among workers, then find the best split among them for a particular node.

+ Parallelizing split finding at different nodes (at same level) -
The process of split finding can be done parallely at two different nodes, having the same parent.

### Proper Unit tests.

This task involves writing unit tests for testing the new feature. It will be done in the following ways,

+ For different n_jobs parameter.

+ For some custom datasets.

+ For different parameters of Decision Tree in general.

### Proper Benchmark Tests.

This task simply involves Benchmarking the new Parallel feature of Decision Trees (or rather GBRT) for various datasets.

+ Forest covertype dataset of Blackard, Jock, and Dean <http://archive.ics.uci.edu/ml/datasets/Covertype>

+ Iris Dataset.

+ Boston-House Dataset.

+ Custom Datasets.

# Timeline:

## Before GSoC:
I would like to have a thorough understanding of Decision Trees, specifically the CART algorithm used in scikit-learn. So I would be reading up lots of literature on this subject. Gaining expertise would be my objective.

## Community Bonding (May 05 - May 29):
Reading up scikit-learn Documentation would be my main focus during this period. At the same time, I would like to complete my PRs and try to get them merged. After that, I plan on taking up a couple of more issues (preferably related to Decision Trees or ensemble) during this period to get an even better understanding of scikit-learn framework.

## Week 1 : May 30 - June 05
Writing Pseudo-code for representing the new split-finding framework. A basic outline is as follows,

* A new method 'para_samples' which would enable parallelizing by disrtibuting the training samples among the processors. Then recollect the results and send back to the caller.
* A new method 'para_features' which would enable parallelizing by disrtibuting the training features among the processors. Then recollect the results and send back to the caller.
* A new inline method for parallelizing the process of splitting at a new node. This method would be placed in 'build' method of class DepthFirstTreeBuilder. This would distribute the two daughter nodes, generated from the current node, to two different processors. It would be done towards the end of the tree where the two subtrees have depth less than some limit and number of samples is less.

## Week 2 & 3: June 06 - June 19

Adding the following checks in the main '__init__' method of class Splitter, in addition to the current checks

* Check for size of dataset. The sample parallelization would take place only if the dataset is larger than some pre-defined threshold dataset size.
* Check for number of dimensions to be used. Only if the dimensions are more than some pre-defined threshold, feature parallelization would occur.

The following check would be added in the 'build' method of class DepthFirstTreeBuilder,

* Check for 'max_depth' and 'depth' parameter. Since node parallelization would be done only towards the end of the tree if and when the number of samples is less and sample parallelization won't be necessary.

Create datastructure and related methods for histograms created during the parallel process. See [Reference](http://www.jmlr.org/papers/volume11/ben-haim10a/ben-haim10a.pdf), Page 3.

## Week 4 : June 20 - June 26
### Inline method for task parallelization.
This would mainly include writing the code for using the 'Embarrasingly Parallel' helper in the method. This would call two split processes in parallel if and when the number of samples is less and the node is towards the end of the node. This would also include managing the inputs and outputs of the two splits and building the tree further. Hence, writing the depth checks, sample-size checks and setting the attributes of the node would be some of the work to be done.

## Week 5 & 6 : June 27 - July 10
### Develop method 'para_samples' for sample parallelization.
This method would be placed in _splitter.pyx and would be called by the 'node_split' method of class BestSplitter, RandomSplitter etc.
This method would be called if the number of samples is large and parallelization can be helpful.
It would distribute the samples among the 'n_jobs' workers which would then use the various splitting classes for finding the best split.
Finally, collect the results, compute the overall result (best split) and return to the caller.

## Week 7 & 8 : July 11 - July 24
### Develop method 'para_features' for feature parallelization.
This method would be placed in _splitter.pyx and would be called by the 'node_split' method of class BestSplitter, RandomSplitter etc. just like the method 'para_samples'.
This method would be called if the number of features is large. Its function is same as that of 'para_samples' except that it would distribute individual features among the workers instead of partitioning the samples.

## Week 9 : July 25 - July 31
### Writing unit tests.
Unit tests will be added in the following ways,

* Testing different 'n_jobs' parameter values.

* Testing different sample_sizes, feature sizes with custom datasets.

* Testing different values of 'max_depth' and other parameters of Decision Tree class.

* Testing for Gradient Boost with Decision Trees (GBRT).

## Week 10 : August 01 - August 07
### Writing benchmarks.
Benchmarks for the following would be added,

* Standard datasets: Iris, Boston-House, Forest covertype dataset.

* A custom dataset.

* Benchmark with varying sample-size.

* Benchmark with varying feature-size.

## Week 11 : August 08 - August 14
### Checking for errors and speedups.
This week is mainly to ponder over the results of the Benchmarks and see if any further speedups can be performed by minor changes in the code. Also, if the benchmarks are not satisfactory, weak areas of the code would be analysed and corrected.

## Week 12 : August 15 - August 21
### Documentation.
This week will include writing extensive documentation about the changes and new features added in Decision Tree and in turn GBRT. This would include writing doctests, attribute documentation, Notes etc. Also, few examples maybe added to popularise using the parallel feature of Decision Trees.

# Scope:

The above tasks will benefit the Decision Tree algorithm in many important ways. It will fulfill our goal of parallelizing Gradient Boost, which will be a huge milestone for scikit-learn. Changing the code at the root Cython level would ensure its robustness and leave minimal scope for error. Most importantly parallelization will bring its efficiency and scalability at par with other state-of-the-art algorithms like that of XGBoost, OpenCV etc.

# References:

* http://www.jmlr.org/papers/volume11/ben-haim10a/ben-haim10a.pdf
* https://arxiv.org/pdf/1603.02754v1.pdf
* http://www.cs.cornell.edu/~kilian/papers/fr819-tyreeA.pdf
* http://zhanpengfang.github.io/418home.html