## Project Overview

The COVID-19 pandemic touches everyone's heart. In this project, we will attempt to use social computing methods to analyze pandemic-related news and rumors, assisting in the research of pandemic information. This is an open-ended assignment. We have provided social data from the pandemic period and encourage students to analyze social trends using news, rumors, and legal documents. (Hint: Apply methods learned in class, such as sentiment analysis, information extraction, and reading comprehension, to analyze the data.)

---

## Data Description

[https://covid19.thunlp.org/](https://covid19.thunlp.org/) provides social data information related to the COVID-19 pandemic, categorized into pandemic-related rumors (CSDC-Rumor), pandemic-related Chinese news (CSDC-News), and pandemic-related legal documents (CSDC-Legal).

### Pandemic-Related Rumors (CSDC-Rumor)
This part of the dataset collects:
(1) **Weibo misinformation data** starting from January 22, 2020, including the content of posts identified as misinformation, publishers, reporters, trial times, and results. As of March 1, 2020, there are a total of 324 original Weibo posts, 31,284 retweets, and 7,912 comments, intended to help researchers analyze the spread of misinformation during the pandemic.
(2) **Data from the Tencent rumor verification platform and DXY misinformation** starting from January 18, 2020. This includes the content of rumors identified as true or false, the time, and the basis used to judge whether it is a rumor. As of March 1, 2020, there are a total of 507 rumor records, of which 124 are factual data. The data distribution is: 420 negative examples, 33 positive examples, and 54 uncertain.

### Pandemic-Related Chinese News (CSDC-News)
This part of the dataset collects news data starting from January 1, 2020, including news titles, content, and keywords. As of March 16, 2020, a total of 148,960 news articles and 1,653,086 corresponding comments have been collected, intended to help researchers analyze news data during the pandemic.

### Pandemic-Related Legal Documents (CSDC-Legal)
This dataset consists of historical pandemic-related items filtered from anonymized legal documents collected from **CAIL**. There are a total of 1,203 records, each containing the document title, case number, and full text, provided for researchers to study legal issues related to the pandemic.

---

## Suggested Approaches

* **Rumor Detection:** How to accurately and quickly identify rumors on social media is an important issue in the field of social computing. Using the provided pandemic-related rumor dataset, students can try different rumor detection methods, such as feature-based [1], neural network-based [2, 3], or propagation model-based methods [4]. A survey [5] summarizes related technologies for rumor detection.
* **News Sentiment Analysis:** Referring to our sentiment analysis assignment, you can use techniques like keyword recognition [6] to conduct sentiment analysis on pandemic-related Chinese news and uncover the underlying sociological reasons behind the sentiments.
* The [THUNLP Weibo](http://weibo.com/n/%E6%B8%85%E5%8D%8E%E8%87%AA%E7%84%B6%E8%AF%AD%E8%A8%80%E5%A4%84%E7%90%86%E5%AE%9E%E9%AA%8C%E5%AE%A4) provides some visualization examples. Students can also use statistical and linguistic methods for text analysis and visualization.

---

## Grading Criteria

This is an open-ended assignment. We will grade the assignment based on aspects such as:

* Reasonableness and novelty of the chosen topic
* Soundness and technical depth of the applied methods
* Completeness of the assignment and engineering effort
* Completeness and analytical depth of the report and sociological analysis

---

## References

[1] Information credibility on twitter. in Proceedings of WWW, 2011.

[2] Detecting rumors from microblogs with recurrent neural networks. in Proceedings of IJCAI, 2016.

[3] A convolutional approach for misinformation identification. in Proceedings of IJCAI, 2017.

[4] The spread of true and false news online. Science, 2018.

[5] False information on web and social media: A survey. arXiv preprint, 2018.

[6] Characterization of the Affective Norms for English Words by Discrete Emotional Categories. Behavior Research Methods, 2007.