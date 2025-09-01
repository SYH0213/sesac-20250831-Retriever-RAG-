
import gradio as gr
import numpy as np
import pandas as pd
import json
from datetime import datetime
import re
import matplotlib.pyplot as plt

# --- 0. 설정 및 데이터 로딩 ---
SEED = 42
rng = np.random.default_rng(SEED)

# 전역 변수로 선언
corpus_df = None
ground_truth = None
parent_map = None

def load_data(filepath="data/corpus.json"):
    global corpus_df, ground_truth, parent_map
    
    # 파일에서 데이터 로드
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    df = pd.DataFrame(data['documents'])
    
    # 날짜 처리 개선
    try:
        df['date'] = pd.to_datetime(df['date'])
    except Exception as e:
        print(f"날짜 변환 오류: {e}")
        # 기본 날짜로 설정
        df['date'] = pd.to_datetime('2023-01-01')
    
    # 시뮬레이션을 위한 의사 임베딩 생성
    # 텍스트 특징에 기반한 결정론적 "임베딩"을 생성합니다.
    df['pseudo_embedding'] = df['text'].apply(lambda x: create_pseudo_embedding(x))
    
    # 부모-자식 관계 매핑 생성
    parent_map = {}
    for doc in data['documents']:
        if '_chunk_' in doc['doc_id']:
            parent_id = doc['doc_id'].split('_chunk_')[0]
            if parent_id not in parent_map:
                parent_map[parent_id] = []
            parent_map[parent_id].append(doc['doc_id'])
            
    corpus_df = df
    ground_truth = data['ground_truth']
    
    return df, data['ground_truth'], parent_map

def create_pseudo_embedding(text, dim=64):
    # 단어를 해싱하고 노이즈를 추가하여 간단한 "임베딩" 생성
    # 이는 결정론적이며 벡터 표현을 시뮬레이션합니다.
    words = text.lower().split()
    if not words:
        return np.zeros(dim)
    
    base_vector = np.zeros(dim)
    for word in words:
        hash_val = hash(word) % dim
        base_vector[hash_val] += 1
        
    # 안정적인 랜덤 노이즈 추가
    noise = rng.random(dim) * 0.1
    embedding = base_vector + noise
    
    # 정규화
    norm = np.linalg.norm(embedding)
    if norm == 0:
        return np.zeros(dim)
    return embedding / norm

# --- 1. 핵심 시뮬레이터 로직 ---

# 1.1. Dense Retriever (벡터 검색)
def dense_retrieval(query_embedding, corpus_df, top_k):
    # 코사인 유사도 계산
    similarities = corpus_df['pseudo_embedding'].apply(lambda x: np.dot(query_embedding, x))
    top_k_indices = similarities.nlargest(top_k).index
    results = corpus_df.loc[top_k_indices].copy()
    results['score'] = similarities[top_k_indices]
    return results

# 1.2. Sparse Retriever (BM25 유사)
def bm25_retrieval(query, corpus_df, top_k):
    query_tokens = set(query.lower().split())
    scores = []
    
    # 간소화된 IDF 계산
    doc_freq = {token: corpus_df['text'].apply(lambda x: token in x.lower()).sum() for token in query_tokens}
    num_docs = len(corpus_df)
    idf = {token: np.log(1 + (num_docs - count + 0.5) / (count + 0.5)) for token, count in doc_freq.items()}

    for _, doc in corpus_df.iterrows():
        doc_tokens = doc['text'].lower().split()
        score = 0
        for token in query_tokens:
            if token in doc_tokens:
                tf = doc_tokens.count(token)
                # 간소화된 BM25 점수 계산 공식
                score += idf.get(token, 0) * (tf * (1.5 + 1)) / (tf + 1.5 * (1 - 0.75 + 0.75 * (len(doc_tokens) / 100)))
        scores.append(score)
        
    scores = pd.Series(scores, index=corpus_df.index)
    # 점수 정규화
    max_score = scores.max()
    if max_score > 0:
        scores /= max_score
        
    top_k_indices = scores.nlargest(top_k).index
    results = corpus_df.loc[top_k_indices].copy()
    results['score'] = scores[top_k_indices]
    return results

# 1.3. 앙상블 Retriever (수정됨)
def ensemble_retrieval(dense_results, bm25_results, alpha):
    # 각 결과에서 doc_id와 score만 추출하여 인덱스 설정
    dense_scores = dense_results[['doc_id', 'score']].set_index('doc_id').rename(columns={'score': 'dense_score'})
    bm25_scores = bm25_results[['doc_id', 'score']].set_index('doc_id').rename(columns={'score': 'bm25_score'})

    # outer join으로 두 점수판을 병합하고, 없는 값은 0으로 채움
    combined_scores = dense_scores.join(bm25_scores, how='outer').fillna(0)

    # 앙상블 점수 계산
    combined_scores['score'] = (alpha * combined_scores['dense_score']) + ((1 - alpha) * combined_scores['bm25_score'])

    # 원본 문서 정보와 합치기 위해, 중복을 제거한 문서 목록 생성
    all_docs = pd.concat([dense_results, bm25_results]).drop_duplicates(subset='doc_id').set_index('doc_id')

    # 문서 정보에 계산된 앙상블 점수 추가
    results = all_docs.join(combined_scores[['score']], how='inner')
    
    # 점수 기준으로 정렬 후 인덱스 리셋
    return results.sort_values(by='score', ascending=False).reset_index()

# 1.4. MultiQuery 시뮬레이션
def simulate_multiquery(query):
    # 간단한 규칙 기반 쿼리 확장
    expansions = [query]
    words = query.split()
    if "python" in words:
        expansions.append(query.replace("python", "파이썬"))
    if "data" in words:
        expansions.append(query + " 분석")
    if "machine learning" in query.lower():
        expansions.append("ML이란?")
    return list(set(expansions))[:3] # 간단하게 3개로 제한

# 1.5. 부모 문서 로직 (수정됨)
def to_parent_documents(results_df, parent_map, corpus_df):
    parent_ids = set()
    for doc_id in results_df['doc_id']:
        if '_chunk_' in doc_id:
            parent_ids.add(doc_id.split('_chunk_')[0])
        else:
            parent_ids.add(doc_id)
    
    # 부모 문서들을 가져오되, 청크로부터 가장 높은 점수를 유지
    parent_docs = corpus_df[corpus_df['doc_id'].isin(parent_ids)].copy()
    
    # 각 부모의 최대 점수 찾기
    scores = {}
    for parent_id in parent_ids:
        child_ids = parent_map.get(parent_id, []) + [parent_id]
        
        # 결과에 포함된 자식/부모 청크들의 점수를 가져옴
        relevant_scores = results_df[results_df['doc_id'].isin(child_ids)]['score']
        
        # 결과에 포함된 청크가 있을 경우에만 max_score 계산
        if not relevant_scores.empty:
            max_score = relevant_scores.max()
            scores[parent_id] = max_score
        else:
            # 이 부모에 해당하는 청크가 결과에 없으면 점수를 0으로 설정
            scores[parent_id] = 0
            
    parent_docs['score'] = parent_docs['doc_id'].map(scores)
    # 점수가 0인 부모는 결과에서 제외
    parent_docs = parent_docs[parent_docs['score'] > 0]
    return parent_docs.sort_values(by='score', ascending=False)

# 1.6. 시간 가중치 점수
def apply_time_weight(results_df, time_decay_lambda):
    today = datetime.now()
    results_df['days_old'] = (today - results_df['date']).dt.days
    results_df['recency_score'] = np.exp(-time_decay_lambda * results_df['days_old'])
    results_df['score'] = (results_df['score'] + results_df['recency_score']) / 2 # 점수 결합
    return results_df.sort_values(by='score', ascending=False)

# 1.7. 긴 컨텍스트 재정렬
def reorder_context(results_df):
    # 간단한 규칙: 정의 -> 예시/코드 순서
    results_df['order'] = 0
    results_df.loc[results_df['text'].str.contains("is the process of|is a subset of|은 ... 기술입니다"), 'order'] = 1
    results_df.loc[results_df['text'].str.contains("Example|Chunk"), 'order'] = 3
    results_df.loc[results_df['text'].str.contains("라이브러리|algorithms"), 'order'] = 2
    return results_df.sort_values(by=['order', 'score'], ascending=[True, False])

# 1.8. 문맥 압축 시뮬레이션
def compress_context(results_df):
    # 처음 2개 문장을 가져와 요약을 시뮬레이션
    def summary(text):
        return ". ".join(re.split(r'(?<=[.!?])\s+', text)[:2]) + "..."

    results_df['original_text'] = results_df['text']
    results_df['text'] = results_df['text'].apply(summary)
    results_df['length_reduction'] = results_df['original_text'].str.len() - results_df['text'].str.len()
    return results_df

# --- 2. 메인 파이프라인 함수 ---
def run_pipeline(query, top_k, fetch_k, ensemble_alpha, time_decay_lambda, use_multiquery, use_parent_doc, use_time_weight, use_reorder, use_compression, filter_lang, filter_year):
    global corpus_df, ground_truth, parent_map
    
    # 코퍼스 필터링
    filtered_corpus = corpus_df.copy()
    if filter_lang != "any":
        filtered_corpus = filtered_corpus[filtered_corpus['lang'] == filter_lang]
    if filter_year > 0:
        filtered_corpus = filtered_corpus[filtered_corpus['date'].dt.year == filter_year]

    # 초기 검색
    query_embedding = create_pseudo_embedding(query)
    
    # MultiQuery
    queries = simulate_multiquery(query) if use_multiquery else [query]
    
    all_dense_results = []
    all_bm25_results = []

    for q in queries:
        q_embedding = create_pseudo_embedding(q)
        all_dense_results.append(dense_retrieval(q_embedding, filtered_corpus, fetch_k))
        all_bm25_results.append(bm25_retrieval(q, filtered_corpus, fetch_k))

    dense_results = pd.concat(all_dense_results).drop_duplicates(subset='doc_id').sort_values('score', ascending=False)
    bm25_results = pd.concat(all_bm25_results).drop_duplicates(subset='doc_id').sort_values('score', ascending=False)

    # 앙상블
    results = ensemble_retrieval(dense_results, bm25_results, ensemble_alpha)
    
    # 후처리
    if use_time_weight:
        results = apply_time_weight(results, time_decay_lambda)
        
    if use_parent_doc:
        results = to_parent_documents(results, parent_map, corpus_df)

    final_results = results.head(top_k)

    if use_reorder:
        final_results = reorder_context(final_results)
        
    if use_compression:
        final_results = compress_context(final_results)

    # --- 3. 지표 시뮬레이션 ---
    true_docs = ground_truth.get(query.lower(), [])
    retrieved_docs = final_results['doc_id'].tolist()
    
    tp = len(set(true_docs) & set(retrieved_docs))
    precision = tp / len(retrieved_docs) if retrieved_docs else 0
    recall = tp / len(true_docs) if true_docs else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    # 가상 비용/지연 시간
    latency = 50 + 20 * fetch_k + (150 if use_multiquery else 0) + (50 if use_compression else 0)
    cost = 0.001 + (0.0005 * fetch_k) + (0.002 if use_multiquery else 0)
    
    metrics = {
        "정밀도": precision, "재현율": recall, "F1 점수": f1,
        "가상 지연 시간 (ms)": latency, "가상 비용 ($)": cost,
        "결과 수": len(final_results)
    }
    
    # --- 4. 시각화 ---
    # 비교 차트
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    # 성능 지표 바 차트
    metrics_df = pd.DataFrame.from_dict({k: v for k, v in metrics.items() if k in ["정밀도", "재현율", "F1 점수"]}, orient='index', columns=['점수'])
    metrics_df.plot(kind='bar', ax=ax[0], legend=False, title="성능 지표")
    ax[0].set_ylabel("점수")
    ax[0].set_ylim(0, 1)
    
    # 비용/지연 시간 바 차트
    cost_df = pd.DataFrame.from_dict({k: v for k, v in metrics.items() if k in ["가상 지연 시간 (ms)", "가상 비용 ($)"]}, orient='index', columns=['값'])
    cost_df.plot(kind='bar', ax=ax[1], secondary_y=['가상 비용 ($)'], title="시뮬레이션된 비용 및 지연 시간")
    
    plt.tight_layout()

    # UI에 표시할 컬럼만 선택하고 이름 변경
    display_columns = {
        'doc_id': 'ID',
        'title': '제목',
        'score': '점수',
        'lang': '언어',
        'date': '날짜',
        'text': '텍스트'
    }
    
    final_results_display = final_results[list(display_columns.keys())].copy()
    final_results_display.rename(columns=display_columns, inplace=True)
    
    # 날짜 형식 변경
    final_results_display['날짜'] = final_results_display['날짜'].dt.strftime('%Y-%m-%d')

    return final_results_display, metrics, fig

# --- Gradio UI ---
def create_ui():
    with gr.Blocks(theme=gr.themes.Soft()) as demo:
        gr.Markdown("# RAG 전략 시뮬레이터")
        gr.Markdown("다양한 검색 전략이 검색 결과와 성능 지표에 미치는 영향을 탐색합니다. 모든 데이터는 로컬에서 시뮬레이션됩니다.")

        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                gr.Markdown("## 제어")
                query = gr.Textbox(label="쿼리", value="what is rag?")
                
                with gr.Accordion("검색 파라미터", open=True):
                    top_k = gr.Slider(1, 20, value=5, step=1, label="Top-k (최종 결과)")
                    fetch_k = gr.Slider(1, 50, value=10, step=1, label="Fetch-k (후보군)")
                    ensemble_alpha = gr.Slider(0, 1, value=0.5, step=0.1, label="앙상블 가중치 (α for Dense)")
                    time_decay_lambda = gr.Slider(0, 0.1, value=0.01, step=0.005, label="시간 감쇠 (λ)")

                with gr.Accordion("전략 토글", open=True):
                    use_multiquery = gr.Checkbox(label="MultiQuery 활성화", value=True)
                    use_parent_doc = gr.Checkbox(label="부모 문서 검색기 활성화", value=True)
                    use_time_weight = gr.Checkbox(label="시간 가중치 점수 활성화", value=True)
                    use_reorder = gr.Checkbox(label="긴 컨텍스트 재정렬 활성화", value=False)
                    use_compression = gr.Checkbox(label="문맥 압축 활성화", value=False)
                
                with gr.Accordion("필터"):
                    filter_lang = gr.Radio(["any", "en", "ko"], label="언어 필터", value="any")
                    filter_year = gr.Number(label="연도 필터 (예: 2023)", value=0)

                run_btn = gr.Button("시뮬레이션 실행", variant="primary")

            with gr.Column(scale=3):
                with gr.Tabs():
                    with gr.TabItem("결과"):
                        gr.Markdown("### Top-k 검색 문서")
                        results_df = gr.DataFrame(headers=['ID', '제목', '점수', '언어', '날짜', '텍스트'])
                    
                    with gr.TabItem("비교"):
                        gr.Markdown("### 성능 및 비용 비교")
                        metrics_output = gr.Label(label="지표")
                        plot_output = gr.Plot(label="차트")
                        
                    with gr.TabItem("검사"):
                        gr.Markdown("### 파이프라인 개요")
                        gr.Markdown('''
                        **1. 필터링:** 언어/연도별로 코퍼스를 필터링합니다.
                        **2. 후보군 가져오기:**
                           - **MultiQuery:** 활성화된 경우, 쿼리를 확장합니다.
                           - **Dense Search:** 의사 임베딩에 대한 코사인 유사도를 계산합니다.
                           - **Sparse Search:** BM25와 유사한 점수를 계산합니다.
                           - 각 검색에서 `fetch_k`개의 후보를 가져옵니다.
                        **3. 앙상블 및 순위 재조정:**
                           - Dense 및 Sparse 결과를 병합합니다.
                           - `점수 = α * dense + (1-α) * sparse`를 사용하여 순위를 매깁니다.
                        **4. 후처리:**
                           - **시간 가중치:** 문서 최신성을 기준으로 점수를 조정합니다.
                           - **부모 문서:** 청크를 부모 문서로 교체합니다.
                           - `top_k`개의 결과를 반환합니다.
                        **5. 최종 단계:**
                           - **재정렬:** 가독성을 위해 결과를 정렬합니다.
                           - **압축:** 압축을 시뮬레이션하기 위해 텍스트를 요약합니다.
                        ''')

        run_btn.click(
            fn=run_pipeline,
            inputs=[query, top_k, fetch_k, ensemble_alpha, time_decay_lambda, use_multiquery, use_parent_doc, use_time_weight, use_reorder, use_compression, filter_lang, filter_year],
            outputs=[results_df, metrics_output, plot_output]
        )
    return demo

if __name__ == "__main__":
    corpus_df, ground_truth, parent_map = load_data()
    app = create_ui()
    app.launch()
