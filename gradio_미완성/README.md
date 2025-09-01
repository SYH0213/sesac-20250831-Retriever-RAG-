
# RAG 전략 시뮬레이터

이 프로젝트는 다양한 RAG(Retrieval-Augmented Generation) 전략의 효과를 시뮬레이션하고 시각화하기 위한 교육용 도구입니다. Python과 Gradio로 제작되었으며, 외부 LLM, 임베딩, 벡터 데이터베이스 서비스를 호출하지 않고 완전히 로컬에서 실행됩니다.

## 개요

이 시뮬레이터의 목표는 RAG 파이프라인의 여러 구성 요소가 최종 검색 결과에 어떻게 영향을 미치는지 직접 체험하며 이해할 수 있도록 돕는 것입니다. 사용자는 파라미터를 조정하고 전략을 바꿔보면서 정밀도, 재현율, 그리고 시뮬레이션된 비용/지연 시간 같은 지표에 미치는 영향을 관찰할 수 있습니다.

모든 검색 및 순위 로직은 재현성과 빠르고 안정적인 오프라인 실행을 보장하기 위해 결정적(deterministic)이고 규칙 기반인 함수를 기반으로 합니다.

## 주요 기능

이 시뮬레이터는 사전 정의된 규칙에 따라 다음과 같은 RAG 기술을 구현합니다:

- **Dense Retrieval (벡터 검색)**: 문서 텍스트에서 생성된 결정적인 의사(pseudo) 임베딩을 사용하여 벡터 유사도를 시뮬레이션합니다.
- **Sparse Retrieval (BM25)**: 토큰 빈도를 기반으로 BM25 점수를 근사 계산합니다.
- **Ensemble (하이브리드 검색)**: 가중 공식을 사용하여 Dense 및 Sparse 점수를 결합합니다: `α * dense + (1-α) * sparse`.
- **MultiQuery**: 재현율을 높이기 위해 초기 쿼리를 여러 변형으로 확장합니다.
- **Parent Document Retriever (부모 문서 검색)**: 문서 청크를 가져오지만 더 나은 컨텍스트를 위해 전체 부모 문서를 반환합니다.
- **Time-Weighted Scoring (시간 가중치)**: 최신 문서의 점수를 높입니다.
- **Long Context Reorder (긴 컨텍스트 재정렬)**: 더 중요한 정보(예: 예시보다 정의)를 먼저 표시하도록 최종 목록을 재정렬합니다.
- **Contextual Compression (문맥 압축)**: 문서 내용을 잘라내어 텍스트 요약을 시뮬레이션합니다.

## 실행 방법

1.  **가상 환경 설정:**
    ```bash
    # macOS/Linux 용
    python3 -m venv .venv
    source .venv/bin/activate

    # Windows 용
    python -m venv .venv
    .venv\Scripts\activate
    ```

2.  **의존성 설치:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Gradio 애플리케이션 실행:**
    ```bash
    python app_gradio.py
    ```

4.  **브라우저에서 열기:**
    브라우저에서 `http://127.0.0.1:7860` 주소로 이동하여 시뮬레이터를 사용하세요.

## 파일 구조

```
.
├── data/
│   └── corpus.json       # 샘플 문서 및 정답 데이터
├── app_gradio.py         # 메인 Gradio 애플리케이션 및 시뮬레이션 로직
├── requirements.txt      # Python 패키지 의존성
└── README.md             # 이 파일
```
